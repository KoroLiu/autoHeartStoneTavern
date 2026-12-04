"""Conservative lab GPU collision guard and fixed-GPU stage launcher for node01."""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import yaml

from autotavern_rl.checkpoint import CheckpointManager, DiskGuardError
from autotavern_rl.dashboard import read_run_status, report_run_status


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
) -> list[int]:
    """Politely poll until `count` GPUs stay strictly idle for `confirm_polls` consecutive checks."""
    needed = max(1, int(confirm_polls))
    streak = 0
    last_selected: list[int] = []
    while True:
        gpus = query_fn()
        idle = sorted(g.index for g in gpus if g.used_mib < max_vram_mib and len(g.pids) == 0)
        if len(idle) >= count:
            candidate = sorted(idle[-count:] if prefer_high_index else idle[:count])
            if streak == 0 or set(candidate).issubset(set(idle)):
                streak += 1
                last_selected = candidate
            else:
                streak = 1
                last_selected = candidate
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
            print(
                f"[lab_guard] Waiting for {count} idle GPUs (currently {len(idle)} free); "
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
    wait_idle: bool = False,
    wait_poll_s: float = 60.0,
    wait_confirm_polls: int = 2,
    yield_on_collision: bool | None = None,
) -> int:
    guard_cfg = yaml.safe_load(guard_cfg_path.read_text(encoding="utf-8"))
    threads_per_gpu = int(guard_cfg.get("threads_per_gpu", 16))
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
        env["OMP_NUM_THREADS"] = str(threads_per_gpu)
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

        if shutil.which("taskset"):
            affinity = build_cpu_affinity_range(n_gpus, threads_per_gpu)
            cmd = ["taskset", "-c", affinity] + torchrun_cmd
        else:
            cmd = torchrun_cmd

        print(f"[lab_guard] Launching on GPUs {selected}: {' '.join(cmd)}", flush=True)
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
    ap.add_argument("--model-cfg", required=True)
    ap.add_argument("--train-cfg", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--guard-cfg", default="configs/lab_guard.yaml")
    ap.add_argument("--text-emb-cache", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--wait-idle", action="store_true", help="Wait politely until enough GPUs are idle, and auto-resume after collision yields")
    ap.add_argument("--wait-poll-s", type=float, default=60.0)
    ap.add_argument("--wait-confirm-polls", type=int, default=2)
    ap.add_argument(
        "--yield-on-collision",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override lab_guard.yaml yield_on_collision (default: false, warn without exiting)",
    )
    args = ap.parse_args()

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
        wait_idle=args.wait_idle,
        wait_poll_s=args.wait_poll_s,
        wait_confirm_polls=args.wait_confirm_polls,
        yield_on_collision=args.yield_on_collision,
    )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
