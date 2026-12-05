"""TDD tests for Stage 2B Task 2: FP32 head isolation under BF16 autocast and precision benchmark."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "bench_precision.py"


def _load_bench_mod():
    spec = importlib.util.spec_from_file_location("bench_precision", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_heads_execute_in_fp32_under_bf16_autocast(tiny_model, tiny_adapter) -> None:
    """Under BF16 autocast, all policy/value/placement heads must run with autocast disabled (FP32 matmul & output)."""
    import taverngym

    seen: dict[str, tuple[torch.dtype, bool]] = {}

    def _hook(name: str):
        def _fn(_mod, _inputs, output):
            out_t = output[0] if isinstance(output, tuple) else output
            seen[name] = (out_t.dtype, bool(torch.is_autocast_enabled("cpu")))
        return _fn

    handles = [
        tiny_model.global_action_head.register_forward_hook(_hook("global_action_head")),
        tiny_model.action_type_head.register_forward_hook(_hook("action_type_head")),
        tiny_model.value_head.register_forward_hook(_hook("value_head")),
        tiny_model.placement_head.register_forward_hook(_hook("placement_head")),
        tiny_model.play_hand_q.register_forward_hook(_hook("play_hand_q")),
    ]
    try:
        env = taverngym.BatchEnv(n_games=1, seed=40000, controlled=(0,), threads=1)
        obs = env.observe()
        batch = tiny_adapter.encode_batch(obs["features"], obs["cards"], device=torch.device("cpu"))
        mask = torch.from_numpy(obs["action_mask"])
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            logits, value, pl_logits = tiny_model(batch, mask)
        assert logits.dtype == torch.float32
        assert value.dtype == torch.float32
        assert pl_logits.dtype == torch.float32
        for head_name, (out_dt, ac_on) in seen.items():
            assert not ac_on, f"{head_name} ran with autocast enabled!"
            assert out_dt == torch.float32, f"{head_name} produced {out_dt} instead of torch.float32"
    finally:
        for h in handles:
            h.remove()


def test_bf16_rounding_stats_detects_swallowed_tiny_step() -> None:
    mod = _load_bench_mod()
    lin = torch.nn.Linear(16, 16, bias=False)
    with torch.no_grad():
        lin.weight.fill_(1.0)
    before = {k: v.detach().clone() for k, v in lin.named_parameters()}

    # Step smaller than BF16 ULP around 1.0 (~0.0078): master changes, BF16 cast stays identical
    with torch.no_grad():
        lin.weight.add_(1e-5)
    st_tiny = mod.compute_bf16_rounding_stats(before, lin)
    assert st_tiny["frac_master_changed"] == pytest.approx(1.0)
    assert st_tiny["frac_bf16_changed"] == pytest.approx(0.0)
    assert st_tiny["bf16_to_master_ratio"] == pytest.approx(0.0)

    # Step larger than BF16 ULP: both master and BF16 cast change
    with torch.no_grad():
        lin.weight.add_(0.05)
    st_big = mod.compute_bf16_rounding_stats(before, lin)
    assert st_big["frac_master_changed"] == pytest.approx(1.0)
    assert st_big["frac_bf16_changed"] == pytest.approx(1.0)
    assert st_big["bf16_to_master_ratio"] == pytest.approx(1.0)

    # Shape mismatch must raise, never silently shrink denominator
    bad_before = {"weight": torch.zeros(4, 4)}
    with pytest.raises(ValueError, match="shape mismatch"):
        mod.compute_bf16_rounding_stats(bad_before, lin)


def test_probe_outputs_detects_unmasked_illegal_logits(tiny_adapter) -> None:
    """_probe_outputs must NOT mask illegal logits itself; a broken model that leaks illegal prob must be caught."""
    import numpy as np
    import taverngym

    mod = _load_bench_mod()

    class _LeakyModel(torch.nn.Module):
        def forward(self, obs, mask):
            bsz = mask.shape[0]
            return torch.zeros((bsz, mask.shape[1]), dtype=torch.float32), torch.zeros(bsz), torch.zeros((bsz, 8))

    env = taverngym.BatchEnv(n_games=1, seed=40000, controlled=(0,), threads=1)
    obs = env.observe()
    _, _, illegal_max = mod._probe_outputs(
        _LeakyModel(), tiny_adapter, obs["features"], obs["cards"], obs["action_mask"], torch.device("cpu"), None
    )
    assert illegal_max > 0.0


def test_bench_precision_refuses_cuda_only_cells_on_cpu_and_nonzero_on_gate_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mod = _load_bench_mod()
    m_path = tmp_path / "model.yaml"
    t_path = tmp_path / "train.yaml"
    m_path.write_text(
        yaml.safe_dump(
            {
                "d_model": 32,
                "n_layers": 1,
                "n_heads": 4,
                "d_ff": 64,
                "dropout": 0.0,
                "text_emb_dim": 16,
                "use_text_emb": False,
                "factored": True,
                "move_cap": 6,
                "no_refreeze": True,
                "cancel_cap": 2,
            }
        ),
        encoding="utf-8",
    )
    t_path.write_text(
        yaml.safe_dump(
            {
                "seed": 40000,
                "mode": "bots",
                "n_games_per_rank": 2,
                "threads_per_rank": 1,
                "target_decisions_per_iter": 64,
                "total_iterations": 2,
                "minibatch_size": 32,
                "micro_batch_size": 16,
                "epochs": 1,
                "diag_sample_frac": 0.0,
            }
        ),
        encoding="utf-8",
    )

    for bad_cell in ("fp32_compile", "bf16_eager", "bf16_compile"):
        with pytest.raises(SystemExit):
            mod.main(
                [
                    "--model-cfg",
                    str(m_path),
                    "--train-cfg",
                    str(t_path),
                    "--iters",
                    "1",
                    "--cells",
                    bad_cell,
                    "--device",
                    "cpu",
                    "--out",
                    str(tmp_path / f"bad_{bad_cell}"),
                ]
            )

    # Parity gate failure must keep JSON report AND return exit code 2 even if --push-run also fails
    monkeypatch.setattr(mod, "_kl_vs_reference", lambda *a, **kw: (0.25, 0.50))
    monkeypatch.setattr(mod.artifact_sync, "is_configured", lambda: False)
    out_fail = tmp_path / "gate_fail"
    rc = mod.main(
        [
            "--model-cfg",
            str(m_path),
            "--train-cfg",
            str(t_path),
            "--iters",
            "1",
            "--cells",
            "fp32_eager",
            "--device",
            "cpu",
            "--out",
            str(out_fail),
            "--push-run",
            "stage2b_bench",
        ]
    )
    assert rc == 2
    rep = json.loads((out_fail / "precision_bench.json").read_text(encoding="utf-8"))
    assert rep["cells"]["fp32_eager"]["parity_gate_passed"] is False


def test_bench_precision_cpu_tiny_runs_fp32_cell(tmp_path: Path) -> None:
    mod = _load_bench_mod()
    m_path = tmp_path / "model.yaml"
    t_path = tmp_path / "train.yaml"
    m_path.write_text(
        yaml.safe_dump(
            {
                "d_model": 32,
                "n_layers": 1,
                "n_heads": 4,
                "d_ff": 64,
                "dropout": 0.0,
                "text_emb_dim": 16,
                "use_text_emb": False,
                "factored": True,
                "move_cap": 6,
                "no_refreeze": True,
                "cancel_cap": 2,
            }
        ),
        encoding="utf-8",
    )
    t_path.write_text(
        yaml.safe_dump(
            {
                "seed": 40000,
                "mode": "bots",
                "n_games_per_rank": 2,
                "threads_per_rank": 1,
                "target_decisions_per_iter": 64,
                "total_iterations": 2,
                "minibatch_size": 32,
                "micro_batch_size": 16,
                "epochs": 1,
                "diag_sample_frac": 0.0,
            }
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "bench_out"
    rc = mod.main(
        [
            "--model-cfg",
            str(m_path),
            "--train-cfg",
            str(t_path),
            "--iters",
            "2",
            "--cells",
            "fp32_eager",
            "--device",
            "cpu",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    rep = json.loads((out_dir / "precision_bench.json").read_text(encoding="utf-8"))
    assert "fp32_eager" in rep["cells"]
    c = rep["cells"]["fp32_eager"]
    assert c["steady_aligned_samples_per_sec"] > 0.0
    assert c["amortized_400_iter_aligned_per_sec"] > 0.0
    assert c["parity_gate_passed"] is True
    assert c["max_first_mb_ratio_err"] < 1e-4
    assert "bf16_rounding" in c
    assert rep["manifest"]["kind"] == "bench_precision"
