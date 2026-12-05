"""Background GPU / CPU / memory / disk sampling into `resources.jsonl` (Stage 2A, spec §5.2 "资源").

`ResourceMonitor` is a daemon thread started by rank 0 of `ppo_train`. Every `interval_s` it takes one
sample, appends it as a JSON line, and keeps it in an in-memory window; `window_summary()` returns
per-GPU mean/max (and CPU, RSS, disk) since the previous call and resets the window, so each training
iteration can log a `resources` summary. Sampling failures are swallowed: monitoring never kills training.

Default sampler: `pynvml` if importable, else `nvidia-smi` CSV; no GPU tooling -> `gpus=[]`.
`foreign_pids` counts compute processes on that GPU whose PID is not in `own_pids` (this run's ranks).
`cpu_pct` is this process's CPU utilisation (100 = one full core) since the previous sample.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

_GIB = 1024.0**3

_GPU_FIELDS = ("util", "mem_used_mb", "mem_total_mb", "power_w", "temp_c")


def _num(x: str) -> float | None:
    x = x.strip()
    try:
        return float(x)
    except ValueError:
        return None  # "[N/A]", "[Not Supported]", ...


UNKNOWN_GPU_ID = "unknown"
_UNSET = object()


def parse_visible_gpu_ids(raw: str | None = None) -> list[int] | None:
    """Parse integer GPU IDs from `CUDA_VISIBLE_DEVICES` (e.g. '4,5,6,7' -> [4, 5, 6, 7]).

    Distinguishes three cases:
      - Unset (`None`): returns `None` (no CUDA remapping; caller may use unfiltered/device index).
      - Explicitly empty (`""`, `"   "`, `"-1"`, `"NoDevFiles"`): returns `[]` (no GPUs visible).
      - Non-integer / UUID / MIG tokens: returns `None` (physical index mapping unknown).
    """
    text = os.environ.get("CUDA_VISIBLE_DEVICES") if raw is None else raw
    if text is None:
        return None
    text = text.strip()
    if not text or text == "-1" or text.lower() == "nodevfiles":
        return []
    ids: list[int] = []
    seen: set[int] = set()
    for part in text.split(","):
        tok = part.strip()
        if not tok:
            continue
        if tok == "-1":
            return []
        if not tok.isdigit():
            return None
        gid = int(tok)
        if gid not in seen:
            seen.add(gid)
            ids.append(gid)
    return ids


def resolve_rank_gpu_id(
    device_type: str,
    device_index: int | None,
    env_val: Any = _UNSET,
) -> int | str | None:
    """Resolve one rank's actual physical GPU index for monitoring.

    Returns:
      - `None` when this rank runs on CPU (no GPU occupied).
      - `int` physical GPU ID when determinable from `device_index` + `CUDA_VISIBLE_DEVICES`.
      - `UNKNOWN_GPU_ID` when CUDA is used but physical index mapping is unknown (e.g. UUID/MIG).
    """
    if device_type != "cuda":
        return None
    idx = 0 if device_index is None else int(device_index)
    if idx < 0:
        return UNKNOWN_GPU_ID
    raw = os.environ.get("CUDA_VISIBLE_DEVICES") if env_val is _UNSET else env_val
    if raw is None:
        return idx
    visible = parse_visible_gpu_ids(str(raw))
    if visible is None:
        return UNKNOWN_GPU_ID
    if 0 <= idx < len(visible):
        return visible[idx]
    return UNKNOWN_GPU_ID


def aggregate_rank_gpu_ids(rank_gpu_ids: Iterable[int | str | None]) -> list[int] | None:
    """Aggregate per-rank GPU IDs collected across DDP ranks for rank-0 `ResourceMonitor`.

    Returns `[]` for pure-CPU jobs, sorted unique `list[int]` when every CUDA rank resolved its
    physical GPU ID, or `None` (unfiltered fallback) if any CUDA rank's mapping was unknown.
    """
    resolved: set[int] = set()
    for item in rank_gpu_ids:
        if item is None:
            continue
        if item == UNKNOWN_GPU_ID:
            return None
        if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
            resolved.add(item)
        else:
            return None
    return sorted(resolved)


def parse_nvidia_smi_resources(
    gpu_csv: str,
    apps_csv: str,
    own_pids: Iterable[int],
    gpu_ids: Iterable[int] | None,
) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,power.draw,
    temperature.gpu` plus `--query-compute-apps=gpu_uuid,pid,used_memory` CSV (noheader, nounits)."""
    own = {int(p) for p in own_pids}
    wanted = None if gpu_ids is None else {int(i) for i in gpu_ids}
    gpus: dict[int, dict[str, Any]] = {}
    uuid_to_idx: dict[str, int] = {}
    for line in gpu_csv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        try:
            idx = int(parts[0])
        except ValueError:
            continue
        uuid_to_idx[parts[1]] = idx
        gpus[idx] = {
            "id": idx,
            **{k: _num(v) for k, v in zip(_GPU_FIELDS, parts[2:7])},
            "foreign_pids": 0,
        }
    for line in apps_csv.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        idx = uuid_to_idx.get(parts[0])
        try:
            pid = int(parts[1])
        except ValueError:
            continue
        if idx is not None and pid not in own:
            gpus[idx]["foreign_pids"] += 1
    return [gpus[i] for i in sorted(gpus) if wanted is None or i in wanted]


def _query_gpus_nvml(gpu_ids: list[int] | None, own_pids: set[int]) -> list[dict[str, Any]] | None:
    """GPU stats via pynvml; None if pynvml is unavailable or fails (caller falls back to nvidia-smi)."""
    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
    except Exception:
        return None
    try:
        out: list[dict[str, Any]] = []
        n = pynvml.nvmlDeviceGetCount()
        for i in range(n):
            if gpu_ids is not None and i not in gpu_ids:
                continue
            h = pynvml.nvmlDeviceGetHandleByIndex(i)
            row: dict[str, Any] = {"id": i, **{k: None for k in _GPU_FIELDS}, "foreign_pids": 0}
            try:
                row["util"] = float(pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
            except Exception:
                pass
            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                row["mem_used_mb"] = float(mem.used) / (1024.0 * 1024.0)
                row["mem_total_mb"] = float(mem.total) / (1024.0 * 1024.0)
            except Exception:
                pass
            try:
                row["power_w"] = float(pynvml.nvmlDeviceGetPowerUsage(h)) / 1000.0
            except Exception:
                pass
            try:
                row["temp_c"] = float(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
            except Exception:
                pass
            try:
                procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
                row["foreign_pids"] = sum(1 for p in procs if int(p.pid) not in own_pids)
            except Exception:
                pass
            out.append(row)
        return out
    except Exception:
        return None
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _query_gpus_smi(gpu_ids: list[int] | None, own_pids: set[int]) -> list[dict[str, Any]]:
    try:
        gpu_csv = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=15,
        )
        apps_csv = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=15,
        )
    except Exception:
        return []
    return parse_nvidia_smi_resources(gpu_csv, apps_csv, own_pids, gpu_ids)


def _rss_gb() -> float | None:
    try:
        import psutil  # type: ignore[import-not-found]

        return float(psutil.Process().memory_info().rss) / _GIB
    except Exception:
        pass
    try:
        with open("/proc/self/statm", encoding="ascii") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / _GIB
    except Exception:
        return None


class DefaultSampler:
    """Callable sampler: GPUs (pynvml -> nvidia-smi -> []), process CPU%, RSS, partition free space."""

    def __init__(
        self,
        disk_path: Path | str = ".",
        gpu_ids: list[int] | None = None,
        own_pids: Iterable[int] | None = None,
    ) -> None:
        self.disk_path = Path(disk_path)
        self.gpu_ids = None if gpu_ids is None else [int(i) for i in gpu_ids]
        self.own_pids = {int(p) for p in (own_pids if own_pids is not None else [os.getpid()])}
        self._last_cpu: tuple[float, float] | None = None

    def _cpu_pct(self) -> float | None:
        now = (time.perf_counter(), time.process_time())
        prev, self._last_cpu = self._last_cpu, now
        if prev is None or now[0] - prev[0] <= 0.0:
            return None
        return 100.0 * (now[1] - prev[1]) / (now[0] - prev[0])

    def __call__(self) -> dict[str, Any]:
        if self.gpu_ids == []:
            gpus: list[dict[str, Any]] = []
        else:
            nvml_gpus = _query_gpus_nvml(self.gpu_ids, self.own_pids)
            gpus = _query_gpus_smi(self.gpu_ids, self.own_pids) if nvml_gpus is None else nvml_gpus
        try:
            disk_free = shutil.disk_usage(self.disk_path).free / _GIB
        except OSError:
            disk_free = None
        return {
            "t": time.time(),
            "gpus": gpus,
            "cpu_pct": self._cpu_pct(),
            "rss_gb": _rss_gb(),
            "disk_free_gb": disk_free,
        }


def _vals(rows: list[dict[str, Any]], key: str) -> list[float]:
    return [float(r[key]) for r in rows if r.get(key) is not None]


class ResourceMonitor(threading.Thread):
    """Daemon thread appending one resource sample per `interval_s` to `out_path` (JSONL)."""

    def __init__(
        self,
        out_path: Path | str,
        interval_s: float = 10.0,
        gpu_ids: list[int] | None = None,
        sampler: Callable[[], dict] | None = None,
        own_pids: Iterable[int] | None = None,
    ) -> None:
        super().__init__(name="ResourceMonitor", daemon=True)
        self.out_path = Path(out_path)
        self.interval_s = float(interval_s)
        if sampler is None:
            sampler = DefaultSampler(disk_path=self.out_path.parent, gpu_ids=gpu_ids, own_pids=own_pids)
        self.sampler = sampler
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._window: list[dict[str, Any]] = []
        self._errors = 0

    def run(self) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        while not self._stop_evt.is_set():
            try:
                sample = self.sampler()
                with open(self.out_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(sample, allow_nan=False) + "\n")
                with self._lock:
                    self._window.append(sample)
            except Exception as exc:
                self._errors += 1
                if self._errors <= 3:
                    print(f"[resource_monitor] sample failed (non-fatal): {exc}", flush=True)
            self._stop_evt.wait(self.interval_s)

    def stop(self, timeout: float = 30.0) -> None:
        self._stop_evt.set()
        if self.is_alive():
            self.join(timeout=timeout)

    def window_summary(self) -> dict[str, Any]:
        """Mean/max per GPU and host stats over samples since the previous call; resets the window."""
        with self._lock:
            rows, self._window = self._window, []
        by_gpu: dict[int, list[dict[str, Any]]] = {}
        for r in rows:
            for g in r.get("gpus") or []:
                by_gpu.setdefault(int(g["id"]), []).append(g)
        gpus: list[dict[str, Any]] = []
        for gid in sorted(by_gpu):
            entry: dict[str, Any] = {"id": gid}
            for k in (*_GPU_FIELDS, "foreign_pids"):
                vals = _vals(by_gpu[gid], k)
                if k != "foreign_pids":
                    entry[f"{k}_mean"] = (sum(vals) / len(vals)) if vals else None
                entry[f"{k}_max"] = max(vals) if vals else None
            gpus.append(entry)
        out: dict[str, Any] = {"n_samples": len(rows), "gpus": gpus}
        for k in ("cpu_pct", "rss_gb"):
            vals = _vals(rows, k)
            out[f"{k}_mean"] = (sum(vals) / len(vals)) if vals else None
            out[f"{k}_max"] = max(vals) if vals else None
        disk = _vals(rows, "disk_free_gb")
        out["disk_free_gb_min"] = min(disk) if disk else None
        return out
