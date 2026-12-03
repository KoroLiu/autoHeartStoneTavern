import pytest

from autotavern_rl.lab_guard import (
    GpuStatus,
    build_cpu_affinity_range,
    detect_foreign_collision,
    parse_nvidia_smi_outputs,
    select_idle_gpus,
    validate_cpu_budget,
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
