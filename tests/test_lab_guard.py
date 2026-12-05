from pathlib import Path
import pytest

from autotavern_rl.lab_guard import (
    GpuStatus,
    build_cpu_affinity_range,
    detect_foreign_collision,
    parse_nvidia_smi_outputs,
    select_idle_gpus,
    validate_cpu_budget,
    wait_for_idle_gpus,
)


def test_select_idle_gpus_rejects_foreign_pid_even_with_low_vram():
    # Review Focus #5: GPU 0 has <1024 MiB but a foreign PID -> must NOT select
    gpus = [
        GpuStatus(index=0, used_mib=300, pids={9999}),
        GpuStatus(index=1, used_mib=18, pids=set()),
        GpuStatus(index=2, used_mib=18, pids=set()),
        GpuStatus(index=4, used_mib=34243, pids={8888}),
    ]
    assert select_idle_gpus(gpus, count=2, max_vram_mib=1024) == [1, 2]
    with pytest.raises(RuntimeError):
        select_idle_gpus(gpus, count=3, max_vram_mib=1024)


def test_detect_foreign_collision_and_cpu_cap():
    gpus = [
        GpuStatus(index=1, used_mib=5000, pids={101, 202}),
        GpuStatus(index=2, used_mib=5000, pids={103}),
    ]
    assert detect_foreign_collision(gpus, owned_gpu_ids=[1, 2], owned_pids={101, 103}) == [(1, 202)]
    assert detect_foreign_collision(gpus, owned_gpu_ids=[2], owned_pids={103}) == []

    validate_cpu_budget(n_gpus=4, threads_per_gpu=16, max_total=112)
    with pytest.raises(ValueError):
        validate_cpu_budget(n_gpus=8, threads_per_gpu=16, max_total=112)
    assert build_cpu_affinity_range(n_gpus=2, threads_per_gpu=16) == "0-31"


def test_parse_nvidia_smi_outputs_matches_uuid_to_index():
    gpu_csv = "0, GPU-aaa, 18\n1, GPU-bbb, 34243\n2, GPU-ccc, 18\n"
    apps_csv = "GPU-bbb, 43210, 34000\n"
    gpus = parse_nvidia_smi_outputs(gpu_csv, apps_csv)
    assert len(gpus) == 3
    assert gpus[0] == GpuStatus(index=0, used_mib=18, pids=set())
    assert gpus[1] == GpuStatus(index=1, used_mib=34243, pids={43210})
    assert gpus[2] == GpuStatus(index=2, used_mib=18, pids=set())


def test_wait_for_idle_gpus_requires_consecutive_idle_polls():
    busy = [GpuStatus(0, 8000, {1}), GpuStatus(1, 8000, {2})]
    idle = [GpuStatus(0, 18, set()), GpuStatus(1, 18, set())]
    # Poll 1: busy, Poll 2: idle (streak=1), Poll 3: busy (streak resets to 0!), Poll 4: idle (1), Poll 5: idle (2 -> pass)
    seq = iter([busy, idle, busy, idle, idle])
    sleeps: list[float] = []
    chosen = wait_for_idle_gpus(
        count=2,
        max_vram_mib=1024,
        poll_interval_s=60,
        confirm_polls=2,
        query_fn=lambda: next(seq),
        sleep_fn=lambda s: sleeps.append(s),
    )
    assert chosen == [0, 1]
    assert len(sleeps) == 4


def test_setup_node01_adds_conda_env_bin_to_path():
    txt = Path("scripts/setup_node01.sh").read_text(encoding="utf-8")
    assert "$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin" in txt


# --- Stage 2A Task 14: 30 s double-check idle, 4-GPU cap, preemptible side workers -------------------

import signal as _signal

import yaml

from autotavern_rl import lab_guard as lg


def test_guard_yaml_has_side_worker_keys():
    cfg = yaml.safe_load(Path("configs/lab_guard.yaml").read_text(encoding="utf-8"))
    assert cfg["idle_poll_s"] == 30
    assert cfg["idle_confirm_polls"] == 2
    assert cfg["max_gpus_total"] == 4
    assert cfg["side_worker_yield"] is True
    assert cfg["yield_on_collision"] is False  # main training still only warns


def test_idle_needs_two_consecutive_polls_then_confirms():
    idle = [GpuStatus(0, 18, set())]
    busy = [GpuStatus(0, 9000, {77})]
    # poll 1 idle, poll 2 taken -> not idle yet; polls 3,4 idle -> confirmed
    seq = iter([idle, busy, idle, idle])
    sleeps: list[float] = []
    got = wait_for_idle_gpus(1, poll_interval_s=30, confirm_polls=2, query_fn=lambda: next(seq), sleep_fn=sleeps.append)
    assert got == [0] and sleeps == [30, 30, 30]


def _node(main_pids=(100, 101)):
    # GPUs 0,1: this user's main training; 2,3: someone else; 4..7 idle
    return [
        GpuStatus(0, 20000, {main_pids[0]}),
        GpuStatus(1, 20000, {main_pids[1]}),
        GpuStatus(2, 20000, {900}),
        GpuStatus(3, 20000, {901}),
        *[GpuStatus(i, 18, set()) for i in range(4, 8)],
    ]


def test_side_worker_budget_counts_own_main_training():
    own = {100, 101}
    gpus = _node()
    assert lg.side_worker_gpu_budget(gpus, max_gpus_total=4, is_own_pid=own.__contains__) == 2
    # side worker may take at most 2 of the 4 idle GPUs
    seq = iter([gpus, gpus])
    got = lg.wait_for_idle_gpus(
        2, poll_interval_s=30, confirm_polls=2, query_fn=lambda: next(seq), sleep_fn=lambda s: None,
        budget_fn=lambda g: lg.side_worker_gpu_budget(g, 4, own.__contains__),
    )
    assert got == [6, 7]
    seq3 = iter([gpus] * 5)
    with pytest.raises(StopIteration):  # 3 GPUs would exceed the 4-GPU total -> keeps waiting
        lg.wait_for_idle_gpus(
            3, poll_interval_s=30, confirm_polls=2, query_fn=lambda: next(seq3), sleep_fn=lambda s: None,
            budget_fn=lambda g: lg.side_worker_gpu_budget(g, 4, own.__contains__),
        )


class _FakeProc:
    def __init__(self, pid: int, finish_after_polls: int | None = None, rc: int = 0):
        self.pid = pid
        self.returncode: int | None = None
        self._left = finish_after_polls
        self._rc = rc
        self.signals: list[int] = []

    def poll(self):
        if self.returncode is None and self._left is not None:
            if self._left <= 0:
                self.returncode = self._rc
            else:
                self._left -= 1
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            raise lg.subprocess.TimeoutExpired("fake", timeout)
        return self.returncode


def _run_side(tmp_path, polls, procs, yield_on=True):
    launched: list[tuple[list[str], dict]] = []
    states: list[tuple[str, dict]] = []
    it_polls = iter(polls)
    it_procs = iter(procs)

    def _popen(cmd, env):
        launched.append((list(cmd), dict(env)))
        return next(it_procs)

    def _signal(proc, sig):
        proc.signals.append(sig)
        proc.returncode = -int(sig)  # the worker saves progress and exits on SIGTERM

    rc = lg.run_side_worker(
        ["python", "-m", "autotavern_rl.eval_suite", "--watch"],
        n_gpus=1,
        guard_cfg={"idle_poll_s": 30, "idle_confirm_polls": 2, "max_gpus_total": 4, "side_worker_yield": yield_on,
                   "threads_per_gpu": 16},
        query_fn=lambda: next(it_polls),
        sleep_fn=lambda s: None,
        popen_fn=_popen,
        signal_fn=_signal,
        owned_pids_fn=lambda proc: {proc.pid},
        is_own_pid=lambda pid: pid in (100, 101, 5000, 5001),
        on_state=lambda st, info: states.append((st, info)),
    )
    return rc, launched, states


def _only7(pids):
    # main training on 0,1; foreign on 2..6; GPU 7 holds `pids` (empty = idle)
    base = [GpuStatus(0, 20000, {100}), GpuStatus(1, 20000, {101})]
    base += [GpuStatus(i, 20000, {900 + i}) for i in range(2, 7)]
    return base + [GpuStatus(7, 18 if not pids else 9000, set(pids))]


def test_side_worker_yields_on_foreign_process_then_restarts_same_cmd(tmp_path):
    p1 = _FakeProc(5000)
    p2 = _FakeProc(5001, finish_after_polls=1, rc=0)
    polls = [
        _only7(()), _only7(()),          # 2 idle polls -> launch p1 on GPU 7
        _only7({5000, 4242}),            # foreign PID 4242 shows up on GPU 7 -> SIGTERM p1, yield
        _only7({4242}),                  # still taken -> keep waiting
        _only7(()), _only7(()),          # idle twice -> relaunch with the same command
        _only7({5001}),                  # p2 runs alone, then finishes
    ]
    rc, launched, states = _run_side(tmp_path, polls, [p1, p2])
    assert rc == 0
    assert len(launched) == 2 and launched[0][0] == launched[1][0]
    assert launched[0][1]["CUDA_VISIBLE_DEVICES"] == "7"
    assert p1.signals == [int(getattr(_signal, "SIGTERM"))]
    assert p2.signals == []
    names = [s for s, _ in states]
    assert names.index("yielded") < names.index("running", names.index("yielded"))
    assert names[-1] == "completed"
    assert dict(states)["yielded"]["collisions"] == [[7, 4242]]


def test_side_worker_kills_after_grace_period_and_without_yield_only_warns(tmp_path):
    # Child ignores SIGTERM -> after 120 s of polling the process group it gets SIGKILL
    stubborn = _FakeProc(5000)
    log: list[tuple[str, float]] = []

    def _signal(proc, sig):
        log.append(("sig", int(sig)))
        if sum(1 for x in log if x[0] == "sig") == 2:  # the hard kill always ends the child
            proc.returncode = -9

    finisher = _FakeProc(5001, finish_after_polls=0, rc=0)
    polls = iter([_only7(()), _only7(()), _only7({5000, 4242}), _only7(()), _only7(()), _only7({5001})])
    procs = iter([stubborn, finisher])
    rc = lg.run_side_worker(
        ["x"],
        n_gpus=1,
        guard_cfg={"idle_poll_s": 30, "idle_confirm_polls": 2, "max_gpus_total": 4, "side_worker_yield": True},
        query_fn=lambda: next(polls),
        sleep_fn=lambda s: log.append(("sleep", s)),
        popen_fn=lambda cmd, env: next(procs),
        signal_fn=_signal,
        owned_pids_fn=lambda proc: {proc.pid},
        group_alive_fn=lambda proc: proc.poll() is None,
        is_own_pid=lambda pid: pid in (100, 101, 5000, 5001),
    )
    assert rc == 0
    sig_pos = [i for i, x in enumerate(log) if x[0] == "sig"]
    assert len(sig_pos) == 2 and log[sig_pos[0]][1] == int(_signal_mod_sigterm())
    grace = sum(x[1] for x in log[sig_pos[0] : sig_pos[1]] if x[0] == "sleep")
    assert grace == 120  # full 120 s grace before the hard kill

    # side_worker_yield: false -> collision only logged, child keeps running to completion
    p = _FakeProc(5000, finish_after_polls=2, rc=0)
    rc2, launched, states = _run_side(
        tmp_path, [_only7(()), _only7(()), _only7({5000, 4242}), _only7({5000, 4242})], [p], yield_on=False
    )
    assert rc2 == 0 and p.signals == [] and "yielded" not in [s for s, _ in states]


def test_yield_waits_for_the_whole_process_group_not_just_the_leader(tmp_path):
    # Codex M3 R1 #13: a child that ignores SIGTERM must not stay on the GPU after the leader exits.
    leader = _FakeProc(5000)
    group = {"alive": True}
    sigs: list[int] = []

    def _signal(proc, sig):
        sigs.append(int(sig))
        proc.returncode = -int(sig)  # leader exits on SIGTERM ...
        if len(sigs) == 2:
            group["alive"] = False  # ... the straggler only dies on SIGKILL

    finisher = _FakeProc(5001, finish_after_polls=0, rc=0)
    polls = iter([_only7(()), _only7(()), _only7({5000, 4242}), _only7(()), _only7(()), _only7({5001})])
    procs = iter([leader, finisher])
    states: list[tuple[str, dict]] = []
    rc = lg.run_side_worker(
        ["x"], n_gpus=1,
        guard_cfg={"idle_poll_s": 30, "idle_confirm_polls": 2, "max_gpus_total": 4, "side_worker_yield": True},
        query_fn=lambda: next(polls), sleep_fn=lambda s: None, popen_fn=lambda c, e: next(procs),
        signal_fn=_signal, owned_pids_fn=lambda proc: {proc.pid},
        group_alive_fn=lambda proc: group["alive"] if proc is leader else proc.poll() is None,
        is_own_pid=lambda pid: pid in (100, 101, 5000, 5001), on_state=lambda st, i: states.append((st, i)),
    )
    assert rc == 0 and len(sigs) == 2  # SIGTERM, then SIGKILL for the surviving group member
    assert dict(states)["yielded"]["group_gone"] is True


def test_idle_confirmation_must_see_the_same_gpus_twice():
    # Codex M3 R1 #10: GPU 6 idle then GPU 7 idle is NOT two confirmations of the same GPU.
    only6 = [GpuStatus(6, 18, set()), GpuStatus(7, 9000, {1})]
    only7 = [GpuStatus(6, 9000, {2}), GpuStatus(7, 18, set())]
    seq = iter([only6, only7, only7])
    sleeps: list[float] = []
    got = wait_for_idle_gpus(1, poll_interval_s=30, confirm_polls=2, query_fn=lambda: next(seq), sleep_fn=sleeps.append)
    assert got == [7] and len(sleeps) == 2


def test_gpu_claims_keep_two_side_workers_apart_and_under_the_cap(tmp_path):
    # Codex M3 R1 #11: a claimed GPU whose job is not yet visible counts as busy and against the 4-GPU cap.
    claims_a = lg.GpuClaims(tmp_path / "claims", owner_pid=111, pid_alive=lambda pid: pid in (111, 222))
    claims_b = lg.GpuClaims(tmp_path / "claims", owner_pid=222, pid_alive=lambda pid: pid in (111, 222))
    # main training on 0,1 (own); 2..5 foreign; 6,7 idle
    node = [GpuStatus(0, 20000, {100}), GpuStatus(1, 20000, {101})]
    node += [GpuStatus(i, 20000, {900 + i}) for i in range(2, 6)]
    node += [GpuStatus(6, 18, set()), GpuStatus(7, 18, set())]
    with claims_a.locked():
        claims_a.claim([7])  # worker A just launched on GPU 7, nothing visible on it yet
    picked: list[str] = []

    def _popen(cmd, env):
        picked.append(env["CUDA_VISIBLE_DEVICES"])
        return _FakeProc(5001, finish_after_polls=0, rc=0)

    rc = lg.run_side_worker(
        ["x"], n_gpus=1, guard_cfg={"idle_poll_s": 30, "idle_confirm_polls": 2, "max_gpus_total": 4},
        query_fn=lambda: node, sleep_fn=lambda s: None, popen_fn=_popen, signal_fn=lambda p, s: None,
        owned_pids_fn=lambda proc: {proc.pid}, group_alive_fn=lambda proc: proc.poll() is None,
        is_own_pid=lambda pid: pid in (100, 101), claims=claims_b,
    )
    assert rc == 0 and picked == ["6"]  # not GPU 7 (claimed by A)
    assert claims_b.active() == {7}  # B released its claim, A's stays
    # main (2) + A's claim (1) -> only 1 more GPU allowed under the cap of 4
    assert lg.side_worker_gpu_budget(node, 4, lambda pid: pid in (100, 101), claims_b.active()) == 1
    # a claim whose owner died is ignored and cleaned up
    dead = lg.GpuClaims(tmp_path / "claims", owner_pid=333, pid_alive=lambda pid: pid == 333)
    # Codex M3 R2 #11: a lock-free read ignores but never deletes (it could race a fresh claim) ...
    assert dead.active() == set() and (tmp_path / "claims" / "gpu_7.json").exists()
    with dead.locked():  # ... only a reader holding the lock cleans up
        assert dead.active(cleanup=True) == set()
    assert not (tmp_path / "claims" / "gpu_7.json").exists()


def test_side_worker_rejects_bad_gpu_counts():
    # Codex M3 R1 #12
    for n in (0, 5):
        with pytest.raises(ValueError):
            lg.run_side_worker(["x"], n_gpus=n, guard_cfg={"max_gpus_total": 4}, query_fn=lambda: [])


def test_interrupted_side_worker_stops_its_job(tmp_path):
    # Codex M3 R1 #14: killing lab_guard (SIGTERM/SIGHUP -> SystemExit) must not orphan the job.
    proc = _FakeProc(5000)
    sigs: list[int] = []

    def _signal(p, sig):
        sigs.append(int(sig))
        p.returncode = -int(sig)

    polls = iter([_only7(()), _only7(()), _only7(())])  # 2 idle confirmations + the re-check under the claim lock
    sleeps = {"n": 0}

    def _sleep(s):
        sleeps["n"] += 1
        if sleeps["n"] == 2:  # first sleep while the job runs: the guard receives SIGTERM
            raise SystemExit(143)

    claims = lg.GpuClaims(tmp_path / "claims", owner_pid=1, pid_alive=lambda pid: True)
    with pytest.raises(SystemExit):
        lg.run_side_worker(
            ["x"], n_gpus=1, guard_cfg={"idle_poll_s": 30, "idle_confirm_polls": 2, "max_gpus_total": 4},
            query_fn=lambda: next(polls), sleep_fn=_sleep, popen_fn=lambda c, e: proc, signal_fn=_signal,
            owned_pids_fn=lambda p: {p.pid}, group_alive_fn=lambda p: p.poll() is None,
            is_own_pid=lambda pid: pid in (100, 101), claims=claims,
        )
    assert sigs and sigs[0] == int(_signal_mod_sigterm())
    assert claims.active() == set()  # claim released on the way out


def test_side_worker_cli_rejects_gpu_ids_and_passes_wait_overrides(monkeypatch, tmp_path):
    # Codex M3 R1 #15
    seen = {}
    monkeypatch.setattr(lg, "run_side_worker", lambda cmd, n, cfg, **kw: seen.update(cfg=cfg, kw=kw) or 0)
    monkeypatch.setattr(lg.signal, "signal", lambda *a: None)
    base = ["lab_guard", "--side-worker", "--n-gpus", "1", "--cmd", "x", "--claims-dir", str(tmp_path / "c")]
    monkeypatch.setattr(lg.sys, "argv", base + ["--gpu-ids", "6"])
    with pytest.raises(SystemExit) as ei:
        lg.main()
    assert ei.value.code == 2
    monkeypatch.setattr(lg.sys, "argv", base + ["--wait-poll-s", "5", "--wait-confirm-polls", "3"])
    with pytest.raises(SystemExit) as ei:
        lg.main()
    assert ei.value.code == 0
    assert seen["cfg"]["idle_poll_s"] == 5 and seen["cfg"]["idle_confirm_polls"] == 3
    assert isinstance(seen["kw"]["claims"], lg.GpuClaims)
    monkeypatch.setattr(lg.sys, "argv", ["lab_guard", "--side-worker", "--n-gpus", "0", "--cmd", "x"])
    with pytest.raises(SystemExit) as ei:
        lg.main()
    assert ei.value.code == 2


def _signal_mod_sigterm():
    return getattr(_signal, "SIGTERM")


def test_side_worker_failure_is_not_restarted(tmp_path):
    bad = _FakeProc(5000, finish_after_polls=0, rc=3)
    rc, launched, states = _run_side(tmp_path, [_only7(()), _only7(())], [bad])
    assert rc == 3 and len(launched) == 1 and states[-1][0] == "failed"


def test_main_cli_wait_poll_defaults_come_from_yaml(monkeypatch, tmp_path):
    seen = {}

    def _fake_launch(**kw):
        seen.update(kw)
        return 0

    monkeypatch.setattr(lg, "launch_guarded_stage", _fake_launch)
    monkeypatch.setattr(
        lg.sys, "argv",
        ["lab_guard", "--n-gpus", "2", "--model-cfg", "m.yaml", "--train-cfg", "t.yaml", "--run-dir", str(tmp_path)],
    )
    with pytest.raises(SystemExit) as ei:
        lg.main()
    assert ei.value.code == 0
    assert seen["wait_poll_s"] is None and seen["wait_confirm_polls"] is None  # resolved from idle_* keys
    cfg = {"idle_poll_s": 30, "idle_confirm_polls": 2}
    assert lg.resolve_wait_settings(cfg, None, None) == (30.0, 2)
    assert lg.resolve_wait_settings(cfg, 5.0, 3) == (5.0, 3)


def test_side_worker_cli_requires_cmd_and_parses(monkeypatch, tmp_path):
    seen = {}

    def _fake_side(cmd, n_gpus, guard_cfg, **kw):
        seen.update(cmd=cmd, n=n_gpus, cfg=guard_cfg, kw=kw)
        return 0

    monkeypatch.setattr(lg, "run_side_worker", _fake_side)
    monkeypatch.setattr(lg.signal, "signal", lambda *a: None)
    monkeypatch.setenv("AUTOTAVERN_ROOT", str(tmp_path))
    monkeypatch.setattr(
        lg.sys, "argv",
        ["lab_guard", "--side-worker", "--n-gpus", "1", "--cmd", "python -m autotavern_rl.eval_suite --watch 'a b'"],
    )
    with pytest.raises(SystemExit) as ei:
        lg.main()
    assert ei.value.code == 0
    assert seen["cmd"] == ["python", "-m", "autotavern_rl.eval_suite", "--watch", "a b"]
    assert seen["n"] == 1 and seen["cfg"]["max_gpus_total"] == 4
    monkeypatch.setattr(lg.sys, "argv", ["lab_guard", "--side-worker", "--n-gpus", "1"])
    with pytest.raises(SystemExit) as ei2:
        lg.main()
    assert ei2.value.code == 2  # argparse error: --cmd missing


def test_run_side_worker_script_uses_tmux_log_and_side_worker_mode():
    txt = Path("scripts/run_side_worker.sh").read_text(encoding="utf-8")
    assert "set -euo pipefail" in txt and "tmux new-session -d" in txt
    assert "--side-worker" in txt and "--cmd" in txt and "--state-file" in txt
    assert "$AUTOTAVERN_ROOT/env_node01.sh" in txt and "tee -a" in txt


def test_job_surviving_sigkill_is_reported_failed_not_yielded(tmp_path):
    # Codex M3 R2 #13: never record `yielded` (and relaunch) while the old job still holds processes.
    proc = _FakeProc(5000)
    states: list[tuple[str, dict]] = []
    launched: list[int] = []

    def _popen(c, e):
        launched.append(1)
        return proc

    def _signal(p, sig):
        p.returncode = -int(sig)  # leader exits, but a group member never does

    polls = iter([_only7(()), _only7(()), _only7({5000, 4242})])
    rc = lg.run_side_worker(
        ["x"], n_gpus=1, guard_cfg={"idle_poll_s": 30, "idle_confirm_polls": 2, "max_gpus_total": 4},
        query_fn=lambda: next(polls), sleep_fn=lambda s: None, popen_fn=_popen, signal_fn=_signal,
        owned_pids_fn=lambda p: {p.pid}, group_alive_fn=lambda p: True,
        is_own_pid=lambda pid: pid in (100, 101, 5000), on_state=lambda st, i: states.append((st, i)),
    )
    assert rc == 1 and len(launched) == 1
    assert [st for st, _ in states][-1] == "failed" and "yielded" not in [st for st, _ in states]


def test_interrupt_right_after_launch_still_stops_the_job(tmp_path):
    # Codex M3 R2 #14: a signal arriving while the "running" state is being recorded must not orphan the job.
    proc = _FakeProc(5000)
    sigs: list[int] = []

    def _signal(p, sig):
        sigs.append(int(sig))
        p.returncode = -int(sig)

    def _on_state(st, info):
        if st == "running":
            raise SystemExit(129)  # SIGHUP handler fires here

    polls = iter([_only7(()), _only7(())])
    with pytest.raises(SystemExit):
        lg.run_side_worker(
            ["x"], n_gpus=1, guard_cfg={"idle_poll_s": 30, "idle_confirm_polls": 2, "max_gpus_total": 4},
            query_fn=lambda: next(polls), sleep_fn=lambda s: None, popen_fn=lambda c, e: proc, signal_fn=_signal,
            owned_pids_fn=lambda p: {p.pid}, group_alive_fn=lambda p: p.poll() is None,
            is_own_pid=lambda pid: pid in (100, 101), on_state=_on_state,
        )
    assert sigs == [int(_signal_mod_sigterm())]


# --- Stage 2B Milestone B3: --init-from passthrough & --side-worker shell operator guard --------------


def test_main_cli_passes_init_from_to_launch_guarded_stage(monkeypatch, tmp_path):
    seen = {}

    def _fake_launch(**kw):
        seen.update(kw)
        return 0

    monkeypatch.setattr(lg, "launch_guarded_stage", _fake_launch)
    monkeypatch.setattr(
        lg.sys,
        "argv",
        [
            "lab_guard",
            "--n-gpus", "4",
            "--model-cfg", "configs/model_paper.yaml",
            "--train-cfg", "configs/ppo_stage2b_run1_paper18m.yaml",
            "--run-dir", str(tmp_path / "run1"),
            "--init-from", str(tmp_path / "ckpt_step_00000600.pt"),
        ],
    )
    with pytest.raises(SystemExit) as ei:
        lg.main()
    assert ei.value.code == 0
    assert seen["init_from"] == str(tmp_path / "ckpt_step_00000600.pt")


def test_launch_guarded_stage_forwards_init_from_to_torchrun(monkeypatch, tmp_path):
    launched_cmds: list[list[str]] = []

    def _fake_popen(cmd, env=None):
        launched_cmds.append(list(cmd))
        return _FakeProc(9000, finish_after_polls=0, rc=0)

    guard_cfg = tmp_path / "guard.yaml"
    guard_cfg.write_text(
        "threads_per_gpu: 4\nmax_total_cpu_threads: 16\nmax_free_vram_mib: 1024\n"
        "poll_interval_s: 0\nmax_runs_gb: 100.0\nmin_partition_free_gb: 0.0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(lg, "query_gpus", lambda: [GpuStatus(i, 18, set()) for i in range(4)])
    monkeypatch.setattr(lg.shutil, "which", lambda _name: None)
    monkeypatch.setattr(lg.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(lg, "_safe_report_status", lambda *a, **kw: None)
    monkeypatch.setattr(lg, "read_run_status", lambda _p: {"status": "completed"})

    ckpt = str(tmp_path / "ckpt_step_00000600.pt")
    rc = lg.launch_guarded_stage(
        n_gpus=4,
        model_cfg="configs/model_paper.yaml",
        train_cfg="configs/ppo_stage2b_run1_paper18m.yaml",
        run_dir=tmp_path / "run1",
        guard_cfg_path=guard_cfg,
        init_from=ckpt,
    )
    assert rc == 0
    assert len(launched_cmds) == 1
    cmd = launched_cmds[0]
    assert "--init-from" in cmd
    idx = cmd.index("--init-from")
    assert cmd[idx + 1] == ckpt


@pytest.mark.parametrize(
    "bad_cmd",
    [
        "python a.py && python b.py",
        "python a.py || python b.py",
        "python a.py; python b.py",
        "python a.py ; python b.py",
        "python a.py | tee out.log",
        "python a.py|tee out.log",
        "python a.py > out.log",
        "python a.py < in.txt",
        "python a.py &",
        "python a.py\npython b.py",
        "   ",
    ],
)
def test_parse_side_worker_cmd_rejects_shell_operators(bad_cmd):
    with pytest.raises(ValueError) as exc_info:
        lg.parse_side_worker_cmd(bad_cmd)
    msg = str(exc_info.value)
    if bad_cmd.strip():
        assert "shell" in msg.lower()
        assert "bash" in msg.lower()


def test_parse_side_worker_cmd_allows_plain_and_quoted_args():
    assert lg.parse_side_worker_cmd("bash /tmp/run_job.sh") == ["bash", "/tmp/run_job.sh"]
    assert lg.parse_side_worker_cmd('python -c "import os; print(1)"') == ["python", "-c", "import os; print(1)"]
    assert lg.parse_side_worker_cmd("python -m foo --sep ';' --tag 'a|b && c'") == [
        "python", "-m", "foo", "--sep", ";", "--tag", "a|b && c",
    ]
    assert lg.parse_side_worker_cmd("python -m autotavern_rl.eval_suite --watch 'a b'") == [
        "python", "-m", "autotavern_rl.eval_suite", "--watch", "a b",
    ]


def test_side_worker_cli_rejects_shell_operators_with_exit_2(monkeypatch, capsys):
    monkeypatch.setattr(lg, "run_side_worker", lambda *a, **kw: pytest.fail("must not launch side worker"))
    monkeypatch.setattr(
        lg.sys,
        "argv",
        ["lab_guard", "--side-worker", "--n-gpus", "1", "--cmd", "python a.py && python b.py"],
    )
    with pytest.raises(SystemExit) as ei:
        lg.main()
    assert ei.value.code == 2
    err = capsys.readouterr().err
    assert "&&" in err and "bash" in err.lower()

