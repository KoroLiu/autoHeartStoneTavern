"""Conservative lab GPU collision guard and fixed-GPU stage launcher for node01."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml

try:  # POSIX only; claims fall back to an in-process lock elsewhere (tests on Windows)
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

from autotavern_rl.checkpoint import CheckpointManager, DiskGuardError
from autotavern_rl.dashboard import (
    push_side_worker_status_if_configured,
    read_run_status,
    report_run_status,
    write_run_task_brief,
)

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


@dataclass(frozen=True)
class GpuStatus:
    index: int
    used_mib: int
    pids: set[int]


def parse_nvidia_smi_outputs(gpu_csv: str, apps_csv: str) -> list[GpuStatus]:
    """Parse CSV outputs of nvidia-smi GPU query and compute-apps query."""
    uuid_to_idx: dict[str, int] = {}
    used_by_idx: dict[int, int] = {}
    pids_by_idx: dict[int, set[int]] = {}

    for line in gpu_csv.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        idx = int(parts[0])
        uuid = parts[1]
        used_mib = int(float(parts[2]))
        uuid_to_idx[uuid] = idx
        used_by_idx[idx] = used_mib
        pids_by_idx[idx] = set()

    for line in apps_csv.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        uuid = parts[0]
        try:
            pid = int(parts[1])
        except ValueError:
            continue
        idx = uuid_to_idx.get(uuid)
        if idx is not None:
            pids_by_idx[idx].add(pid)

    return [GpuStatus(index=i, used_mib=used_by_idx[i], pids=pids_by_idx[i]) for i in sorted(used_by_idx)]


def query_gpus() -> list[GpuStatus]:
    gpu_csv = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    apps_csv = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    )
    return parse_nvidia_smi_outputs(gpu_csv, apps_csv)


def select_idle_gpus(
    gpus: list[GpuStatus],
    count: int,
    max_vram_mib: int = 1024,
    prefer_high_index: bool = True,
) -> list[int]:
    """Select `count` strictly idle GPUs (low VRAM AND zero running compute PIDs).

    Defaults to `prefer_high_index=True` (e.g., picking GPUs [6, 7] on an 8-GPU node) to avoid
    colliding with scripts that default to GPU 0 when CUDA_VISIBLE_DEVICES is unset.
    """
    idle = sorted(g.index for g in gpus if g.used_mib < max_vram_mib and len(g.pids) == 0)
    if len(idle) < count:
        raise RuntimeError(
            f"Requested {count} idle GPUs (<{max_vram_mib} MiB, 0 PIDs), but only {len(idle)} available: {idle}"
        )
    chosen = idle[-count:] if prefer_high_index else idle[:count]
    return sorted(chosen)


def wait_for_idle_gpus(
    count: int,
    max_vram_mib: int = 1024,
    poll_interval_s: float = 60.0,
    confirm_polls: int = 2,
    query_fn: Callable[[], list[GpuStatus]] = query_gpus,
    sleep_fn: Callable[[float], None] = time.sleep,
    on_wait_tick: Callable[[int, int], None] | None = None,
    prefer_high_index: bool = True,
    budget_fn: Callable[[list[GpuStatus]], int] | None = None,
) -> list[int]:
    """Politely poll until `count` GPUs stay strictly idle for `confirm_polls` consecutive checks.

    `budget_fn(gpus)` (side workers) caps how many GPUs this caller may take right now; a poll where
    `count` exceeds the budget counts as "not idle" and resets the confirmation streak.
    """
    needed = max(1, int(confirm_polls))
    streak = 0
    last_selected: list[int] = []
    while True:
        gpus = query_fn()
        idle = sorted(g.index for g in gpus if g.used_mib < max_vram_mib and len(g.pids) == 0)
        within_budget = budget_fn is None or count <= int(budget_fn(gpus))
        if len(idle) >= count and within_budget:
            if streak > 0 and set(last_selected).issubset(set(idle)):
                streak += 1  # the SAME GPUs stayed idle since the previous poll
            else:
                streak = 1  # first sighting, or the earlier pick got busy: re-pick and restart confirmation
                last_selected = sorted(idle[-count:] if prefer_high_index else idle[:count])
            candidate = last_selected
            if streak >= needed:
                return last_selected
            print(
                f"[lab_guard] Found {len(idle)} idle GPUs {candidate} "
                f"(confirm {streak}/{needed}); rechecking in {poll_interval_s:.0f}s...",
                flush=True,
            )
        else:
            if streak > 0:
                print("[lab_guard] Idle GPU count dropped during confirmation; resetting wait.", flush=True)
            streak = 0
            budget_note = "" if within_budget else f", over the {count}-GPU budget"
            print(
                f"[lab_guard] Waiting for {count} idle GPUs (currently {len(idle)} free{budget_note}); "
                f"rechecking in {poll_interval_s:.0f}s...",
                flush=True,
            )
        if on_wait_tick is not None:
            try:
                on_wait_tick(len(idle), streak)
            except Exception as exc:
                print(f"[lab_guard] Wait-tick status hook warning (non-fatal): {exc}", flush=True)
        sleep_fn(poll_interval_s)


def detect_foreign_collision(
    gpus: list[GpuStatus],
    owned_gpu_ids: list[int],
    owned_pids: set[int],
) -> list[tuple[int, int]]:
    """Return list of (gpu_index, foreign_pid) for any external process found on our GPUs."""
    owned_set = set(owned_gpu_ids)
    collisions: list[tuple[int, int]] = []
    for g in gpus:
        if g.index not in owned_set:
            continue
        for pid in sorted(g.pids):
            if pid not in owned_pids:
                collisions.append((g.index, pid))
    return collisions


def validate_cpu_budget(n_gpus: int, threads_per_gpu: int, max_total: int = 112) -> None:
    total = int(n_gpus) * int(threads_per_gpu)
    if total > max_total:
        raise ValueError(
            f"CPU budget exceeded: {n_gpus} GPUs * {threads_per_gpu} threads = {total} > max_total ({max_total})"
        )


def resolve_omp_threads(
    guard_cfg: dict[str, Any] | None,
    threads_per_gpu: int,
    cli_override: int | None = None,
) -> int:
    """Resolve OMP_NUM_THREADS independently of RAYON_NUM_THREADS (defaults to `threads_per_gpu`)."""
    raw = cli_override if cli_override is not None else (guard_cfg or {}).get("omp_threads_per_gpu")
    if raw is None:
        return int(threads_per_gpu)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"omp_threads_per_gpu must be a positive int or None, got {raw!r}")
    if raw < 1:
        raise ValueError(f"omp_threads_per_gpu must be >= 1, got {raw}")
    if raw > int(threads_per_gpu):
        raise ValueError(
            f"omp_threads_per_gpu ({raw}) must not exceed threads_per_gpu ({int(threads_per_gpu)})"
        )
    return int(raw)


def build_cpu_affinity_range(n_gpus: int, threads_per_gpu: int, start_core: int = 0) -> str:
    total = int(n_gpus) * int(threads_per_gpu)
    return f"{start_core}-{start_core + total - 1}"


def _descendant_pids(root_pid: int) -> set[int]:
    """Collect root_pid and all descendant PIDs on Linux via /proc (falls back to {root_pid})."""
    owned = {root_pid}
    proc = Path("/proc")
    if not proc.exists():
        return owned
    children_map: dict[int, list[int]] = {}
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text(encoding="utf-8")
            rparen = stat.rfind(")")
            fields = stat[rparen + 2 :].split()
            ppid = int(fields[1])
            children_map.setdefault(ppid, []).append(int(entry.name))
        except OSError:
            continue
    stack = [root_pid]
    while stack:
        curr = stack.pop()
        for ch in children_map.get(curr, ()):
            if ch not in owned:
                owned.add(ch)
                stack.append(ch)
    return owned


def _safe_report_status(
    run_dir: Path,
    status: str,
    reason: str = "",
    *,
    notify: bool = False,
    notify_title: str | None = None,
) -> None:
    try:
        report_run_status(
            run_dir,
            status,
            reason=reason,
            push=True,
            notify=notify,
            notify_title=notify_title,
        )
    except Exception as exc:
        print(f"[lab_guard] Status push failed (non-fatal): {exc}", flush=True)


def launch_guarded_stage(
    n_gpus: int,
    model_cfg: str,
    train_cfg: str,
    run_dir: Path,
    guard_cfg_path: Path,
    gpu_ids: list[int] | None = None,
    resume: bool = False,
    text_emb_cache: str | None = None,
    init_from: str | None = None,
    library_path: str | None = None,
    curves_path: str | None = None,
    wait_idle: bool = False,
    wait_poll_s: float | None = None,
    wait_confirm_polls: int | None = None,
    yield_on_collision: bool | None = None,
    omp_threads_per_gpu: int | None = None,
) -> int:
    guard_cfg = yaml.safe_load(guard_cfg_path.read_text(encoding="utf-8"))
    wait_poll_s, wait_confirm_polls = resolve_wait_settings(guard_cfg, wait_poll_s, wait_confirm_polls)
    threads_per_gpu = int(guard_cfg.get("threads_per_gpu", 16))
    omp_threads = resolve_omp_threads(guard_cfg, threads_per_gpu, cli_override=omp_threads_per_gpu)
    max_total_cpu = int(guard_cfg.get("max_total_cpu_threads", 112))
    max_vram = int(guard_cfg.get("max_free_vram_mib", 1024))
    poll_s = int(guard_cfg.get("poll_interval_s", 30))
    prefer_high_gpu = bool(guard_cfg.get("prefer_high_gpu_index", True))
    should_yield = (
        bool(yield_on_collision)
        if yield_on_collision is not None
        else bool(guard_cfg.get("yield_on_collision", False))
    )

    validate_cpu_budget(n_gpus, threads_per_gpu, max_total_cpu)

    # Persist optional plain-Chinese task_brief from train YAML before waiting_gpu push so homepage shows it immediately.
    try:
        tcfg_raw = yaml.safe_load(Path(train_cfg).read_text(encoding="utf-8"))
        if isinstance(tcfg_raw, dict) and tcfg_raw.get("task_brief") is not None:
            write_run_task_brief(run_dir, tcfg_raw.get("task_brief"))
    except Exception as exc:
        print(f"[lab_guard] task_brief pre-load warning (non-fatal): {exc}", flush=True)

    # Pre-flight disk check before reserving GPUs
    ckpt_mgr = CheckpointManager(
        run_dir=run_dir,
        max_runs_gb=float(guard_cfg.get("max_runs_gb", 15.0)),
        min_free_gb=float(guard_cfg.get("min_partition_free_gb", 20.0)),
        keep_full=int(guard_cfg.get("keep_full_checkpoints", 2)),
    )
    try:
        ckpt_mgr.check_disk_quota()
    except DiskGuardError as exc:
        _safe_report_status(
            run_dir,
            "failed",
            f"启动前磁盘空间不足: {exc}",
            notify=True,
            notify_title=f"[磁盘拦截] {run_dir.name}: 磁盘空间不足",
        )
        raise

    should_resume = resume
    resumed_after_collision = False
    while True:
        if gpu_ids is not None:
            gpus = query_gpus()
            if len(gpu_ids) != n_gpus:
                raise ValueError(f"--gpu-ids count ({len(gpu_ids)}) != --n-gpus ({n_gpus})")
            selected = list(gpu_ids)
            collisions = detect_foreign_collision(gpus, selected, set())
            if collisions:
                raise RuntimeError(f"Requested GPUs are not idle; foreign processes found: {collisions}")
        elif wait_idle:
            _safe_report_status(
                run_dir,
                "waiting_gpu",
                f"排队等待 {n_gpus} 张空闲 GPU（死人开关已暂停）",
            )
            selected = wait_for_idle_gpus(
                count=n_gpus,
                max_vram_mib=max_vram,
                poll_interval_s=wait_poll_s,
                confirm_polls=wait_confirm_polls,
                on_wait_tick=lambda free_n, streak: _safe_report_status(
                    run_dir,
                    "waiting_gpu",
                    f"排队等待 {n_gpus} 张空闲 GPU（当前空闲 {free_n} 张，确认 {streak}/{max(1, int(wait_confirm_polls))}）",
                ),
                prefer_high_index=prefer_high_gpu,
            )
        else:
            selected = select_idle_gpus(
                query_gpus(),
                count=n_gpus,
                max_vram_mib=max_vram,
                prefer_high_index=prefer_high_gpu,
            )

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in selected)
        env["OMP_NUM_THREADS"] = str(omp_threads)
        env["RAYON_NUM_THREADS"] = str(threads_per_gpu)
        if guard_cfg.get("nccl_p2p_disable", False):
            env["NCCL_P2P_DISABLE"] = "1"

        torchrun_cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            f"--nproc_per_node={n_gpus}",
            "--standalone",
            "-m",
            "autotavern_rl.ppo_train",
            "--model-cfg",
            model_cfg,
            "--train-cfg",
            train_cfg,
            "--run-dir",
            str(run_dir),
        ]
        if should_resume or ckpt_mgr.latest_path() is not None:
            torchrun_cmd.append("--resume")
        if text_emb_cache:
            torchrun_cmd.extend(["--text-emb-cache", text_emb_cache])
        if init_from:
            torchrun_cmd.extend(["--init-from", str(init_from)])
        if library_path:
            torchrun_cmd.extend(["--library", str(library_path)])
        if curves_path:
            torchrun_cmd.extend(["--curves", str(curves_path)])

        affinity: str | None = None
        if shutil.which("taskset"):
            affinity = build_cpu_affinity_range(n_gpus, threads_per_gpu)
            cmd = ["taskset", "-c", affinity] + torchrun_cmd
        else:
            cmd = torchrun_cmd

        print(
            f"[lab_guard] Launching on GPUs {selected} "
            f"(OMP={omp_threads}, RAYON={threads_per_gpu}, affinity={affinity}): {' '.join(cmd)}",
            flush=True,
        )
        start_reason = (
            f"撞卡礼让后已重新分配 GPU {selected}，自动断点续训"
            if resumed_after_collision
            else f"已分配 GPU {selected}，训练运行中"
        )
        _safe_report_status(
            run_dir,
            "running",
            start_reason,
            notify=resumed_after_collision,
            notify_title=f"[自动恢复] {run_dir.name}: 已重新分配 GPU {selected}" if resumed_after_collision else None,
        )
        resumed_after_collision = False
        proc = subprocess.Popen(cmd, env=env)
        signaled_reason: str | None = None
        warned_collisions: set[tuple[int, int]] = set()

        while proc.poll() is None:
            time.sleep(poll_s)
            if proc.poll() is not None:
                break
            try:
                ckpt_mgr.check_disk_quota()
            except DiskGuardError as exc:
                print(f"[lab_guard] DISK GUARD TRIGGERED: {exc}. Sending SIGUSR1...", flush=True)
                if signaled_reason is None:
                    if _signal_process_tree(proc, _stop_signal()):
                        signaled_reason = "disk"
                    _safe_report_status(
                        run_dir,
                        "failed",
                        f"磁盘空间保护触发: {exc}",
                        notify=True,
                        notify_title=f"[磁盘熔断] {run_dir.name}: 磁盘空间触发保护",
                    )
                continue

            try:
                curr_gpus = query_gpus()
                owned = _descendant_pids(proc.pid)
                collisions = detect_foreign_collision(curr_gpus, selected, owned)
                if collisions and signaled_reason is None:
                    if should_yield:
                        print(
                            f"[lab_guard] FOREIGN GPU COLLISION DETECTED: {collisions}. Sending graceful stop...",
                            flush=True,
                        )
                        if _signal_process_tree(proc, _stop_signal()):
                            signaled_reason = "collision"
                        _safe_report_status(
                            run_dir,
                            "waiting_gpu",
                            f"检测到外源占卡 {collisions}，正在优雅保存断点并礼让退场",
                        )
                    else:
                        new_cols = [c for c in collisions if c not in warned_collisions]
                        if new_cols:
                            warned_collisions.update(new_cols)
                            print(
                                f"[lab_guard] Notice: foreign process detected on GPUs {new_cols} "
                                f"(yield_on_collision=False; keeping training running).",
                                flush=True,
                            )
            except Exception as exc:
                print(f"[lab_guard] Warning: nvidia-smi poll failed: {exc}", flush=True)

        rc = int(proc.returncode or 0)
        if signaled_reason == "collision":
            if wait_idle:
                print("[lab_guard] Yielded cleanly on collision; waiting for idle GPUs to auto-resume...", flush=True)
                _safe_report_status(
                    run_dir,
                    "waiting_gpu",
                    f"已安全礼让退出，正在排队等待 {n_gpus} 张空闲 GPU 自动续训",
                )
                should_resume = True
                resumed_after_collision = True
                continue
            _safe_report_status(
                run_dir,
                "waiting_gpu",
                "检测到外源占卡已安全保存并礼让退出（未启用 --wait-idle）",
                notify=True,
                notify_title=f"[撞卡礼让] {run_dir.name}: 已保存断点退出",
            )
            return rc

        existing = read_run_status(run_dir).get("status")
        if existing == "halted_anomaly":
            return rc if rc != 0 else 2
        if signaled_reason == "disk":
            return rc if rc != 0 else 3
        if rc == 0:
            if existing != "completed":
                _safe_report_status(run_dir, "completed", "训练阶段正常结束")
        else:
            if existing != "failed":
                _safe_report_status(
                    run_dir,
                    "failed",
                    f"训练进程异常退出 (exit_code={rc})",
                    notify=True,
                    notify_title=f"[异常退出] {run_dir.name}: exit_code={rc}",
                )
        return rc


def resolve_wait_settings(
    guard_cfg: dict, wait_poll_s: float | None, wait_confirm_polls: int | None
) -> tuple[float, int]:
    """CLI values win; otherwise `idle_poll_s` / `idle_confirm_polls` from lab_guard.yaml (30 s, 2 polls)."""
    poll = float(wait_poll_s) if wait_poll_s is not None else float(guard_cfg.get("idle_poll_s", 30))
    confirm = int(wait_confirm_polls) if wait_confirm_polls is not None else int(guard_cfg.get("idle_confirm_polls", 2))
    return poll, confirm


# --- Side workers (Stage 2A Task 14): preemptible jobs on spare GPUs ------------------------------

SIDE_WORKER_YIELD_TIMEOUT_S = 120.0
SIDE_WORKER_KILL_WAIT_S = 30.0
_SHELL_OPS_2 = ("&&", "||", ">>", "<<", ">&", "<&", "|&", ";;")
_SHELL_OPS_1 = frozenset({";", "|", "&", ">", "<", "\n"})


def _find_unquoted_shell_operator(raw_cmd: str) -> str | None:
    """Return the first unquoted POSIX shell control/redirection operator in `raw_cmd`, or None."""
    in_single = False
    in_double = False
    i = 0
    n = len(raw_cmd)
    while i < n:
        ch = raw_cmd[i]
        if in_single:
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        two = raw_cmd[i : i + 2]
        if two in _SHELL_OPS_2:
            return two
        if ch in _SHELL_OPS_1:
            return ch
        i += 1
    return None


def parse_side_worker_cmd(raw_cmd: str) -> list[str]:
    """Parse `--cmd` with `shlex.split` and reject unquoted shell operators (since Popen uses shell=False)."""
    argv = shlex.split(raw_cmd)
    op = _find_unquoted_shell_operator(raw_cmd)
    if op is not None:
        raise ValueError(
            f"--cmd is executed via shlex.split + Popen(shell=False) and does not run a shell; "
            f"found unquoted shell operator {op!r}. Write multi-step or redirected commands into a script "
            f"and pass e.g. 'bash /tmp/my_job.sh'."
        )
    if not argv:
        raise ValueError("--cmd must not be empty")
    return argv


def _pid_is_own_user(pid: int) -> bool:
    """True if `pid` runs under this user's real UID (Linux /proc); False when unknown."""
    getuid = getattr(os, "getuid", None)
    if getuid is None:
        return False
    try:
        for line in Path(f"/proc/{int(pid)}/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("Uid:"):
                return int(line.split()[1]) == getuid()
    except (OSError, ValueError, IndexError):
        return False
    return False


def _pid_alive(pid: int) -> bool:
    if os.name != "posix":
        return True  # conservative: never treat a claim as stale where we cannot check
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class GpuClaims:
    """Node-local registry of GPUs claimed by this user's side workers (`gpu_<i>.json` + a lock file).

    A job needs tens of seconds before its CUDA context shows up in nvidia-smi; claims close that window
    so two side workers can neither pick the same GPU nor jointly exceed `max_gpus_total`. Claims whose
    owner PID is gone are ignored and removed.
    """

    def __init__(self, root: Path, owner_pid: int | None = None, pid_alive: Callable[[int], bool] = _pid_alive):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.owner_pid = int(owner_pid if owner_pid is not None else os.getpid())
        self._pid_alive = pid_alive
        self._tlock = threading.Lock()

    @contextlib.contextmanager
    def locked(self):
        with self._tlock, open(self.root / ".lock", "a+", encoding="utf-8") as fh:
            flock = getattr(fcntl, "flock", None) if fcntl is not None else None
            if flock is not None:
                flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if flock is not None:
                    flock(fh.fileno(), fcntl.LOCK_UN)

    def active(self, cleanup: bool = False) -> set[int]:
        """Claimed GPU indices with a live owner. Stale files are only deleted when `cleanup` is True, which
        callers pass only while holding `locked()` (a lock-free reader must never delete a fresh claim)."""
        out: set[int] = set()
        for f in self.root.glob("gpu_*.json"):
            try:
                idx = int(f.stem.split("_", 1)[1])
                pid = int(json.loads(f.read_text(encoding="utf-8"))["pid"])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if self._pid_alive(pid):
                out.add(idx)
            elif cleanup:
                f.unlink(missing_ok=True)
        return out

    def claim(self, gpus: list[int]) -> None:
        for i in gpus:
            (self.root / f"gpu_{int(i)}.json").write_text(
                json.dumps({"pid": self.owner_pid, "ts": time.time()}), encoding="utf-8"
            )

    def release(self, gpus: list[int]) -> None:
        for i in gpus:
            f = self.root / f"gpu_{int(i)}.json"
            try:
                if int(json.loads(f.read_text(encoding="utf-8"))["pid"]) == self.owner_pid:
                    f.unlink(missing_ok=True)
            except (OSError, ValueError, KeyError, TypeError):
                continue


def side_worker_gpu_budget(
    gpus: list[GpuStatus],
    max_gpus_total: int,
    is_own_pid: Callable[[int], bool] = _pid_is_own_user,
    claimed: set[int] | None = None,
) -> int:
    """GPUs a new side worker may still take: `max_gpus_total` minus GPUs already used by this user
    (any process with this user's UID: main training, other side workers) or claimed by a side worker."""
    own = {g.index for g in gpus if any(is_own_pid(pid) for pid in g.pids)} | set(claimed or ())
    return max(0, int(max_gpus_total) - len(own))


def _popen_side(cmd: list[str], env: dict[str, str]) -> subprocess.Popen:
    # Own session/process group so a yield reaches the whole job tree (python + its workers).
    return subprocess.Popen(cmd, env=env, start_new_session=(os.name == "posix"))


def _signal_side(proc: subprocess.Popen, sig: int) -> None:
    killpg = getattr(os, "killpg", None)
    if killpg is not None:
        try:
            killpg(proc.pid, sig)  # start_new_session=True -> process group id == leader pid
            return
        except OSError:
            pass
    try:
        proc.send_signal(sig)
    except OSError:
        pass


def _group_alive(proc: subprocess.Popen) -> bool:
    """True while any process of the job's process group still exists (leader already reaped or not)."""
    killpg = getattr(os, "killpg", None)
    if killpg is None:
        return proc.poll() is None
    try:
        killpg(proc.pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _stop_side_job(
    proc: subprocess.Popen,
    signal_fn: Callable[[subprocess.Popen, int], None],
    group_alive_fn: Callable[[subprocess.Popen], bool],
    sleep_fn: Callable[[float], None],
) -> bool:
    """SIGTERM the job's process group, give the WHOLE group 120 s to exit, then SIGKILL what is left.

    Returns True once the group is gone (False if processes survived even SIGKILL + 30 s)."""

    def _gone() -> bool:
        return proc.poll() is not None and not group_alive_fn(proc)

    signal_fn(proc, int(signal.SIGTERM))
    waited = 0.0
    while waited < SIDE_WORKER_YIELD_TIMEOUT_S:
        if _gone():
            return True
        sleep_fn(1.0)
        waited += 1.0
    print("[lab_guard] side job still alive 120 s after SIGTERM; sending SIGKILL to its process group", flush=True)
    signal_fn(proc, int(getattr(signal, "SIGKILL", signal.SIGTERM)))
    waited = 0.0
    while waited < SIDE_WORKER_KILL_WAIT_S:
        if _gone():
            return True
        sleep_fn(1.0)
        waited += 1.0
    return _gone()


def _safe_run_label(raw: str | None) -> str | None:
    if not raw or not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s or s.startswith(".") or not _SAFE_NAME_RE.match(s):
        return None
    return s


def _argv_flag_value(argv: Sequence[str], flag: str) -> str | None:
    prefix = f"{flag}="
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(prefix):
            return tok[len(prefix) :]
    return None


_ASCII_UINT_RE = re.compile(r"^[0-9]{1,9}$")


def _parse_ascii_uint(raw: str | None) -> int | None:
    if not raw or not isinstance(raw, str) or not _ASCII_UINT_RE.match(raw):
        return None
    return int(raw)


_LOCAL_PATH_RE = re.compile(
    r"(?:[A-Za-z]:[\\/][^\s\"'<>|、，,；;：:）\]」]+|(?:(?<=^)|(?<=[\s(\[「（、，,；;：:]))(?:~/[^\s\"'<>|、，,；;：:）\]」]+|/[A-Za-z0-9._-]+(?:/[^\s\"'<>|、，,；;：:）\]」]+)+))"
)


def summarize_side_worker_cmd(argv: Sequence[str], *, summary: str = "") -> dict[str, Any]:
    """Extract path-free, privacy-safe summary metadata (`kind`, `target_run`, `detail`, `summary`) from a side-worker argv."""
    tokens = [str(x) for x in argv]
    explicit_summary = _LOCAL_PATH_RE.sub("[path]", re.sub(r"\s+", " ", str(summary or "")).strip())[:240]
    if "autotavern_rl.eval_suite" in tokens:
        target_run = _safe_run_label(_argv_flag_value(tokens, "--push-run"))
        env_preset = (_argv_flag_value(tokens, "--env-preset") or "").strip()
        tiers_raw = (_argv_flag_value(tokens, "--r1-tiers") or "").strip()
        tiers = [t.strip().upper() for t in tiers_raw.split(",") if t.strip()]
        dec_raw = (_argv_flag_value(tokens, "--decoding") or "").strip()
        decodings = [d.strip().lower() for d in dec_raw.split(",") if d.strip()]
        r2_val = _argv_flag_value(tokens, "--r2")
        r2_modes = (
            [m.strip().lower() for m in r2_val.split(",") if m.strip()]
            if r2_val is not None
            else None
        )
        has_r3 = bool(_argv_flag_value(tokens, "--r3-pool"))
        allow_add = "--allow-add-subtasks" in tokens

        # Extract step number from --ckpt basename or --name without exposing any path
        ckpt_raw = _argv_flag_value(tokens, "--ckpt") or ""
        name_raw = _argv_flag_value(tokens, "--name") or ""
        step_m = re.search(r"step[_-]?0*(\d+)", Path(ckpt_raw).name, re.IGNORECASE) or re.search(
            r"step[_-]?0*(\d+)", name_raw, re.IGNORECASE
        )
        step_lbl = f"step {step_m.group(1)}" if step_m else ""

        stride_n = _parse_ascii_uint(_argv_flag_value(tokens, "--step-stride"))
        stotal_n = _parse_ascii_uint(_argv_flag_value(tokens, "--shard-total"))
        sidx_n = _parse_ascii_uint(_argv_flag_value(tokens, "--shard-index"))
        shard_desc = ""
        shard_bit = ""
        if stotal_n is not None and stotal_n > 1 and sidx_n is not None:
            shard_bit = f"shard {sidx_n + 1}/{stotal_n}"
            shard_desc = f"（第 {sidx_n + 1}/{stotal_n} 路并行分片）"

        is_37_2 = env_preset == "37.2" or "T5" in tiers
        is_full_37_2 = is_37_2 and ("greedy" in decodings) and (len(tiers) >= 5 or "T5" in tiers)
        is_quick_curve = (
            ("--watch" in tokens or stride_n is not None)
            and decodings == ["sample"]
            and len(tiers) >= 2
            and "T5" not in tiers
        )
        is_r2_backfill = allow_add and bool(r2_modes)

        if is_r2_backfill:
            mode_tag = "R2 补考"
        elif is_full_37_2:
            mode_tag = f"37.2 终局全量{(' · ' + step_lbl) if step_lbl else ''}"
        elif is_quick_curve:
            mode_tag = "37.2 过程快考" if is_37_2 else "过程快考"
        else:
            mode_tag = "37.2 外考" if is_37_2 else "R1/R2/R3 评估"

        bits = [mode_tag]
        if tiers:
            tier_txt = "T0～T5" if tiers == ["T0", "T1", "T2", "T3", "T4", "T5"] else "/".join(tiers)
            dec_txt = "+".join(decodings) if decodings else "s+g"
            bits.append(f"{tier_txt}({dec_txt})")
        if r2_modes:
            bits.append("R2")
        if has_r3:
            bits.append("R3")
        if stride_n is not None and stride_n > 0:
            bits.append(f"stride {stride_n}")
        if shard_bit:
            bits.append(shard_bit)
        elif "--every-slim" in tokens:
            bits.append("watch slim")

        stride_desc = f"每隔 {stride_n} 轮抽考一次，" if (stride_n is not None and stride_n > 0) else ""
        r2_desc = " + R2 288题" if r2_modes else ("（不含 R2）" if r2_modes == [] else "")
        if is_r2_backfill:
            auto_sum = (
                f"Plan B R2 补考{shard_desc}：{stride_desc}给 {target_run or '主线模型'} 补跑 288 题 TavernBench（network），"
                "跳过已完 R1、自动补齐 R2 成长曲线。"
            )
        elif is_full_37_2:
            auto_sum = (
                f"Plan B 终局全量外考{('（' + step_lbl + '）') if step_lbl else ''}：给 {target_run or '主线模型'} "
                f"跑 37.2 全 6 档（T0～T5 × sample/greedy）{r2_desc}，产出正式成绩单。"
            )
        elif is_quick_curve:
            tier_txt = "/".join(tiers)
            auto_sum = (
                f"Plan B 过程快考{shard_desc}：{stride_desc}给 {target_run or '主线模型'} 跑 "
                f"{'37.2 ' if is_37_2 else ''}R1（{tier_txt} sample）{r2_desc}，用于绘制连续成长曲线。"
            )
        else:
            auto_sum = (
                f"给 {target_run or '主线模型'} 做离线三把尺子外考{shard_desc}：{stride_desc}考完自动回传 R1/R2/R3 成绩单。"
            )
        return {
            "kind": "eval",
            "target_run": target_run,
            "detail": " · ".join(bits),
            "summary": explicit_summary or auto_sum,
        }

    if "autotavern_rl.ppo_train" in tokens:
        run_dir_raw = _argv_flag_value(tokens, "--run-dir")
        target_run = _safe_run_label(Path(run_dir_raw).name) if run_dir_raw else None
        train_cfg_raw = _argv_flag_value(tokens, "--train-cfg")
        cfg_name = _safe_run_label(Path(train_cfg_raw).name) if train_cfg_raw else None
        detail = f"训练任务 · {cfg_name}" if cfg_name else "训练任务"
        auto_sum = (
            f"后台排队/运行的训练实验 {target_run or ''}（配置 {cfg_name or '默认'}），空闲显卡就绪后自动开跑并同步看板。"
        ).strip()
        return {
            "kind": "train",
            "target_run": target_run,
            "detail": detail,
            "summary": explicit_summary or auto_sum,
        }

    basenames = {Path(tok).name for tok in tokens if tok and not tok.startswith("-")}
    if "build_stage2c_library.py" in basenames:
        auto_sum = "离线组装 Stage 2C 混合标定对手库（规则电脑 + 2B 强策略轨迹），用于训练中后期抗压能力。"
        return {"kind": "task", "target_run": None, "detail": "构建 Stage 2C 标定对手库", "summary": explicit_summary or auto_sum}
    if "audit_library.py" in basenames:
        auto_sum = "检查对手库是否存在训练/考试泄漏、多样性不足或缩放越界，守住实验科学底线。"
        return {"kind": "task", "target_run": None, "detail": "审计对手库质量与隔离性", "summary": explicit_summary or auto_sum}

    return {
        "kind": "task",
        "target_run": None,
        "detail": "后台副任务",
        "summary": explicit_summary or "实验室空闲显卡上的礼让式后台副任务（遇他人用卡会自动礼让暂停，空闲后自动续跑）。",
    }


class _LatestStatusPusher:
    """Single-slot non-blocking background uploader so slow telemetry never delays GPU collision detection."""

    def __init__(self, send_fn: Callable[..., bool] = push_side_worker_status_if_configured) -> None:
        self._send_fn = send_fn
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._pending: dict[str, Any] | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._loop, name="side-worker-status-push", daemon=True)
        self._thread.start()

    def submit(self, payload: dict[str, Any]) -> None:
        with self._lock:
            if self._closed:
                return
            self._pending = dict(payload)
        self._wake.set()

    def _loop(self) -> None:
        while True:
            self._wake.wait(timeout=1.0)
            self._wake.clear()
            while True:
                with self._lock:
                    item = self._pending
                    self._pending = None
                    closing = self._closed
                if item is None:
                    if closing:
                        return
                    break
                try:
                    self._send_fn(**item)
                except Exception as exc:
                    print(f"[lab_guard] Side-worker status push error (non-fatal): {exc}", flush=True)

    def close(self, timeout_s: float = 2.0) -> None:
        with self._lock:
            self._closed = True
        self._wake.set()
        self._thread.join(timeout=max(0.0, float(timeout_s)))


def run_side_worker(
    cmd: list[str],
    n_gpus: int,
    guard_cfg: dict,
    *,
    query_fn: Callable[[], list[GpuStatus]] = query_gpus,
    sleep_fn: Callable[[float], None] = time.sleep,
    popen_fn: Callable[[list[str], dict[str, str]], subprocess.Popen] = _popen_side,
    signal_fn: Callable[[subprocess.Popen, int], None] = _signal_side,
    owned_pids_fn: Callable[[subprocess.Popen], set[int]] = lambda proc: _descendant_pids(proc.pid),
    group_alive_fn: Callable[[subprocess.Popen], bool] = _group_alive,
    is_own_pid: Callable[[int], bool] = _pid_is_own_user,
    claims: GpuClaims | None = None,
    on_state: Callable[[str, dict], None] | None = None,
    worker_name: str | None = None,
    worker_summary: str = "",
    push_status: bool = False,
    heartbeat_s: float = 60.0,
) -> int:
    """Run `cmd` on idle GPUs as a preemptible side job; return its exit code once it ends on its own.

    Each launch first waits for `n_gpus` GPUs that stay idle (the same GPUs) for `idle_confirm_polls`
    consecutive polls and fit under `max_gpus_total` (counting this user's processes and other side
    workers' claims), then claims them under the node-wide lock. While the job runs, a foreign process on
    its GPUs makes it yield (when `side_worker_yield`): SIGTERM to its process group, up to 120 s for the
    whole group to exit, then SIGKILL; state `yielded`; then it waits for idle GPUs again and relaunches
    the same command (the job resumes from its own checkpoint). A non-zero exit that was not caused by a
    yield is returned as is (no crash loop). If this function itself is interrupted (SIGTERM/SIGHUP via
    the CLI, Ctrl-C, an error), the running job is stopped the same way before the exception propagates.
    """
    poll_s, confirm = resolve_wait_settings(guard_cfg, None, None)
    max_total = int(guard_cfg.get("max_gpus_total", 4))
    n = int(n_gpus)
    if not (1 <= n <= max_total):
        raise ValueError(f"side worker needs 1 <= n_gpus <= max_gpus_total ({max_total}), got {n}")
    max_vram = int(guard_cfg.get("max_free_vram_mib", 1024))
    should_yield = bool(guard_cfg.get("side_worker_yield", True))
    threads = int(guard_cfg.get("threads_per_gpu", 16)) * n
    prefer_high = bool(guard_cfg.get("prefer_high_gpu_index", True))
    claimed_now: dict[str, set[int]] = {"set": set()}
    telemetry_on = bool(push_status and worker_name)
    cmd_meta = (
        summarize_side_worker_cmd(cmd, summary=worker_summary)
        if telemetry_on
        else {"kind": "task", "target_run": None, "detail": "", "summary": ""}
    )
    pusher = _LatestStatusPusher(push_side_worker_status_if_configured) if telemetry_on else None
    last_push = {"mono": float("-inf")}
    launches = 0

    def _push(
        state_name: str,
        *,
        gpus: Sequence[int] | None = None,
        rc: int | None = None,
        reason: str = "",
        force: bool = True,
    ) -> None:
        if pusher is None or not worker_name:
            return
        try:
            now_m = time.monotonic()
            if not force and (now_m - last_push["mono"]) < max(1.0, float(heartbeat_s)):
                return
            last_push["mono"] = now_m
            pusher.submit(
                {
                    "worker_name": worker_name,
                    "state": state_name,
                    "n_gpus": n,
                    "gpus": list(gpus) if gpus else [],
                    "kind": str(cmd_meta["kind"]),
                    "target_run": cmd_meta["target_run"],
                    "detail": str(cmd_meta["detail"]),
                    "summary": str(cmd_meta.get("summary") or ""),
                    "launch": launches,
                    "rc": rc,
                    "reason": reason,
                }
            )
        except Exception as exc:
            print(f"[lab_guard] side worker telemetry enqueue warning (non-fatal): {exc}", flush=True)

    def _state(name: str, **info: object) -> None:
        print(f"[lab_guard] side worker: {name} {info}", flush=True)
        if on_state is not None:
            try:
                on_state(name, dict(info))
            except Exception as exc:
                print(f"[lab_guard] side worker state hook failed (non-fatal): {exc}", flush=True)
        raw_gpus = info.get("gpus")
        gpus_list = [int(g) for g in raw_gpus] if isinstance(raw_gpus, (list, tuple)) else []
        raw_rc = info.get("rc")
        rc_val = int(raw_rc) if isinstance(raw_rc, int) else None
        reason_str = str(info.get("reason") or "")
        _push(name, gpus=gpus_list, rc=rc_val, reason=reason_str, force=True)

    def _query_with_claims(cleanup: bool = False) -> list[GpuStatus]:
        # GPUs claimed by other side workers count as busy (their job may not be visible on the GPU yet).
        cl = claims.active(cleanup=cleanup) if claims is not None else set()
        claimed_now["set"] = cl
        return [GpuStatus(g.index, max(g.used_mib, max_vram) if g.index in cl else g.used_mib, g.pids) for g in query_fn()]

    def _budget(gpus: list[GpuStatus]) -> int:
        return side_worker_gpu_budget(gpus, max_total, is_own_pid, claimed_now["set"])

    try:
        while True:
            _state("waiting_gpu", n_gpus=n)
            try:
                selected = wait_for_idle_gpus(
                    count=n,
                    max_vram_mib=max_vram,
                    poll_interval_s=poll_s,
                    confirm_polls=confirm,
                    query_fn=_query_with_claims,
                    sleep_fn=sleep_fn,
                    on_wait_tick=lambda free_n, streak: _push(
                        "waiting_gpu",
                        gpus=[],
                        reason=f"排队等待 {n} 卡（空闲 {free_n} 张，确认 {streak}/{max(1, int(confirm))}）",
                        force=False,
                    ),
                    prefer_high_index=prefer_high,
                    budget_fn=_budget,
                )
            except (KeyboardInterrupt, SystemExit):
                _push("stopped", gpus=[], reason="排队期间收到停止信号", force=True)
                raise
            except Exception as exc:
                _push("failed", gpus=[], reason=f"排队检测异常: {type(exc).__name__}", force=True)
                raise
            if claims is not None:
                with claims.locked():  # re-check and claim atomically w.r.t. other side workers on this node
                    fresh = _query_with_claims(cleanup=True)
                    idle_now = {g.index for g in fresh if g.used_mib < max_vram and not g.pids}
                    if not set(selected) <= idle_now or _budget(fresh) < n:
                        print("[lab_guard] side worker: GPUs taken during claim; waiting again", flush=True)
                        continue
                    claims.claim(selected)
            try:
                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in selected)
                env["OMP_NUM_THREADS"] = str(threads)
                env["RAYON_NUM_THREADS"] = str(threads)
                launches += 1
                proc = popen_fn(list(cmd), env)
                yielded_on: list[tuple[int, int]] | None = None
                group_gone = True
                try:  # covers everything from launch on: any interruption stops the job before propagating
                    _state("running", gpus=list(selected), pid=int(proc.pid), launch=launches)
                    warned: set[tuple[int, int]] = set()
                    while True:
                        sleep_fn(poll_s)
                        if proc.poll() is not None:
                            break
                        try:
                            collisions = detect_foreign_collision(query_fn(), selected, owned_pids_fn(proc))
                        except Exception as exc:
                            print(f"[lab_guard] Warning: nvidia-smi poll failed: {exc}", flush=True)
                            _push("running", gpus=list(selected), force=False)
                            continue
                        if not collisions:
                            _push("running", gpus=list(selected), force=False)
                            continue
                        if not should_yield:
                            new = [c for c in collisions if c not in warned]
                            if new:
                                warned.update(new)
                                print(f"[lab_guard] side worker: foreign process on {new} (side_worker_yield=false; keep running)", flush=True)
                            _push("running", gpus=list(selected), force=False)
                            continue
                        yielded_on = collisions
                        group_gone = _stop_side_job(proc, signal_fn, group_alive_fn, sleep_fn)
                        break
                except (KeyboardInterrupt, SystemExit):
                    if proc.poll() is None or group_alive_fn(proc):
                        print("[lab_guard] side worker interrupted; stopping its job before exiting", flush=True)
                        _stop_side_job(proc, signal_fn, group_alive_fn, time.sleep)
                    _push("stopped", gpus=list(selected), reason="运行期间收到停止信号", force=True)
                    raise
                except Exception as exc:
                    if proc.poll() is None or group_alive_fn(proc):
                        print("[lab_guard] side worker error; stopping its job before exiting", flush=True)
                        _stop_side_job(proc, signal_fn, group_alive_fn, time.sleep)
                    _push("failed", gpus=list(selected), reason=f"运行监控异常: {type(exc).__name__}", force=True)
                    raise
                rc = proc.returncode
                if yielded_on is not None and not group_gone:
                    # Processes survived SIGKILL: do not pretend we yielded, and do not start another copy.
                    _state("failed", gpus=list(selected), collisions=[list(c) for c in yielded_on], rc=rc,
                           reason="job processes survived SIGKILL after yield")
                    return 1
                if yielded_on is not None:
                    _state("yielded", gpus=list(selected), collisions=[list(c) for c in yielded_on], rc=rc,
                           group_gone=True)
                    continue
                rc = int(rc or 0)
                _state("completed" if rc == 0 else "failed", gpus=list(selected), rc=rc)
                return rc
            finally:
                if claims is not None:
                    with claims.locked():
                        claims.release(selected)
    finally:
        if pusher is not None:
            pusher.close(timeout_s=2.0)


def _append_state_file(path: Path, state: str, info: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": time.time(), "state": state, **info}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _stop_signal() -> int:
    return int(getattr(signal, "SIGUSR1", signal.SIGTERM))


def _signal_process_tree(proc: subprocess.Popen, sig: int) -> bool:
    """Signal ONLY worker descendants (never torchrun itself, which dies immediately on SIGUSR1)."""
    workers = _descendant_pids(proc.pid) - {proc.pid}
    if not workers:
        return False
    sent = False
    for pid in sorted(workers):
        try:
            os.kill(pid, sig)
            sent = True
        except OSError:
            pass
    return sent


def main() -> None:
    ap = argparse.ArgumentParser(description="Safe fixed-GPU lab launcher with collision & disk guard")
    ap.add_argument("--n-gpus", type=int, required=True)
    ap.add_argument("--gpu-ids", default=None, help="Optional comma-separated explicit GPU IDs")
    ap.add_argument("--model-cfg", default=None, help="Main training: model YAML (required unless --side-worker)")
    ap.add_argument("--train-cfg", default=None, help="Main training: train YAML (required unless --side-worker)")
    ap.add_argument("--run-dir", default=None, help="Main training: run directory (required unless --side-worker)")
    ap.add_argument(
        "--side-worker",
        action="store_true",
        help="Run --cmd as a preemptible side job on idle GPUs (yields to foreign processes, re-queues)",
    )
    ap.add_argument("--cmd", default=None, help="Side-worker command line (one string, shell-style quoting)")
    ap.add_argument("--worker-name", default=None, help="Side worker: session/display name for VPS queue status push")
    ap.add_argument("--summary", default="", help="Side worker: optional plain-Chinese task summary shown on VPS dashboard")
    ap.add_argument("--state-file", default=None, help="Side worker: append state transitions as JSON lines")
    ap.add_argument(
        "--claims-dir",
        default=None,
        help="Side worker: node-local GPU claim registry shared by this user's side workers "
        "(default: $AUTOTAVERN_ROOT/side_workers/.claims, else ~/.autotavern/side_worker_claims)",
    )
    ap.add_argument("--guard-cfg", default="configs/lab_guard.yaml")
    ap.add_argument("--text-emb-cache", default=None)
    ap.add_argument("--init-from", default=None, help="Main training: initialize weights from checkpoint (passed through to ppo_train.py)")
    ap.add_argument("--library", default=None, help="Main training (Stage 2C): training opponent library .jsonl.gz (passed through to ppo_train.py)")
    ap.add_argument("--curves", default=None, help="Main training (Stage 2C): calibrated tier curves .json (passed through to ppo_train.py)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--wait-idle", action="store_true", help="Wait politely until enough GPUs are idle, and auto-resume after collision yields")
    ap.add_argument("--wait-poll-s", type=float, default=None, help="Default: idle_poll_s in lab_guard.yaml (30)")
    ap.add_argument(
        "--wait-confirm-polls", type=int, default=None, help="Default: idle_confirm_polls in lab_guard.yaml (2)"
    )
    ap.add_argument(
        "--yield-on-collision",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override lab_guard.yaml yield_on_collision (default: false, warn without exiting)",
    )
    ap.add_argument(
        "--omp-threads-per-gpu",
        type=int,
        default=None,
        help="Optional OMP_NUM_THREADS override decoupled from RAYON_NUM_THREADS (default: threads_per_gpu)",
    )
    args = ap.parse_args()

    if args.side_worker:
        if not args.cmd:
            ap.error("--side-worker requires --cmd")
        if args.gpu_ids:
            ap.error("--gpu-ids is not supported with --side-worker (GPUs are picked from idle ones under the cap)")
        try:
            side_argv = parse_side_worker_cmd(args.cmd)
        except ValueError as exc:
            ap.error(str(exc))
        guard_cfg = dict(yaml.safe_load(Path(args.guard_cfg).read_text(encoding="utf-8")) or {})
        if args.wait_poll_s is not None:
            guard_cfg["idle_poll_s"] = args.wait_poll_s
        if args.wait_confirm_polls is not None:
            guard_cfg["idle_confirm_polls"] = args.wait_confirm_polls
        max_total = int(guard_cfg.get("max_gpus_total", 4))
        if not (1 <= args.n_gpus <= max_total):
            ap.error(f"--n-gpus must be between 1 and max_gpus_total ({max_total}) for a side worker")
        state_path = Path(args.state_file) if args.state_file else None
        if args.claims_dir:
            claims_dir = Path(args.claims_dir)
        elif os.environ.get("AUTOTAVERN_ROOT"):
            claims_dir = Path(os.environ["AUTOTAVERN_ROOT"]) / "side_workers" / ".claims"
        else:
            claims_dir = Path.home() / ".autotavern" / "side_worker_claims"

        def _exit_on_signal(signum, _frame):
            raise SystemExit(128 + int(signum))  # unwinds run_side_worker, which stops the job first

        for name in ("SIGTERM", "SIGHUP"):
            if hasattr(signal, name):
                signal.signal(getattr(signal, name), _exit_on_signal)
        worker_name = _safe_run_label(args.worker_name) or (
            _safe_run_label(state_path.parent.name) if state_path else None
        )
        side_kwargs: dict[str, Any] = {
            "claims": GpuClaims(claims_dir),
            "on_state": (lambda st, info: _append_state_file(state_path, st, info)) if state_path else None,
        }
        if worker_name:
            side_kwargs["worker_name"] = worker_name
            side_kwargs["worker_summary"] = str(args.summary or "")
            side_kwargs["push_status"] = True
        code = run_side_worker(
            side_argv,
            args.n_gpus,
            guard_cfg,
            **side_kwargs,
        )
        raise SystemExit(code)
    missing = [f"--{k.replace('_', '-')}" for k in ("model_cfg", "train_cfg", "run_dir") if not getattr(args, k)]
    if missing:
        ap.error(f"main training requires {', '.join(missing)}")

    gpu_ids = [int(x) for x in args.gpu_ids.split(",") if x.strip()] if args.gpu_ids else None
    code = launch_guarded_stage(
        n_gpus=args.n_gpus,
        model_cfg=args.model_cfg,
        train_cfg=args.train_cfg,
        run_dir=Path(args.run_dir),
        guard_cfg_path=Path(args.guard_cfg),
        gpu_ids=gpu_ids,
        resume=args.resume,
        text_emb_cache=args.text_emb_cache,
        init_from=args.init_from,
        library_path=args.library,
        curves_path=args.curves,
        wait_idle=args.wait_idle,
        wait_poll_s=args.wait_poll_s,
        wait_confirm_polls=args.wait_confirm_polls,
        yield_on_collision=args.yield_on_collision,
        omp_threads_per_gpu=args.omp_threads_per_gpu,
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
