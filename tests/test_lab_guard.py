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
