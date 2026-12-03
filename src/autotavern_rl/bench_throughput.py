"""Throughput & numerical parity benchmarker for single-GPU and node01 multi-GPU calibration."""

from __future__ import annotations

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch
import taverngym

from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.env_runner import EnvRunner
from autotavern_rl.episode_buffer import collect_complete_episodes
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.ppo_train import TrainConfig, ppo_update_step

_STAGE_DECISIONS = 310_000_000.0  # Paper Table 7: 300 iterations * ~1.05M decisions


def _measure_logit_drift_vs_fp32(
    model: EntityTransformerPolicy,
    adapter: ObsAdapter,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    use_compile: bool,
) -> float:
    if amp_dtype is None and not use_compile:
        return 0.0
    env = taverngym.BatchEnv(n_games=8, seed=42, controlled=(0,), threads=2)
    obs = env.observe()
    batch = adapter.encode_batch(obs["features"], obs["cards"], device=device)
    mask = torch.from_numpy(obs["action_mask"]).to(device)
    model.eval()
    with torch.no_grad():
        ref_logits, _, _ = model(batch, mask)
        cand_model = torch.compile(model, mode="reduce-overhead") if (use_compile and device.type == "cuda") else model
        ctx = torch.amp.autocast("cuda", dtype=amp_dtype) if (amp_dtype is not None and device.type == "cuda") else nullcontext()
        with ctx:
            cand_logits, _, _ = cand_model(batch, mask)
    legal_diff = (cand_logits.float() - ref_logits.float()).abs()[mask]
    return float(legal_diff.max().item()) if legal_diff.numel() > 0 else 0.0


def benchmark_config(
    model_cfg: ModelConfig,
    n_games: int,
    threads: int,
    target_decisions: int = 8192,
    precision: str = "fp32",
    use_compile: bool = False,
    allow_tf32: bool = False,
    device: torch.device | None = None,
) -> dict[str, float | str | bool]:
    """Measure combined rollout + PPO update throughput and fp32 numerical parity."""
    dev = device if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.cuda.reset_peak_memory_stats(dev)

    adapter = ObsAdapter(taverngym.layout())
    static_meta, text_emb = load_or_build_card_tables(None, use_text_emb=False, text_emb_dim=model_cfg.text_emb_dim)
    base_model = EntityTransformerPolicy(model_cfg, adapter.dims, static_meta, text_emb).to(dev)
    amp_dt = torch.bfloat16 if (precision == "amp_bf16" and dev.type == "cuda") else None

    max_logit_diff = _measure_logit_drift_vs_fp32(base_model, adapter, dev, amp_dt, use_compile)

    model: torch.nn.Module = base_model
    if use_compile and dev.type == "cuda":
        model = torch.compile(model, mode="reduce-overhead")
    opt = torch.optim.AdamW(base_model.parameters(), lr=3e-4)
    runner = EnvRunner(n_games=n_games, seed=101, threads=threads, controlled=(0,))
    tcfg = TrainConfig(
        minibatch_size=min(8192, max(256, target_decisions // 2)),
        micro_batch_size=min(512, max(128, target_decisions // 4)),
        epochs=1,
        precision=precision,
        allow_tf32=allow_tf32,
        compile=use_compile,
    )

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    batch = collect_complete_episodes(
        runner=runner,
        model=model,
        adapter=adapter,
        target_decisions=target_decisions,
        device=dev,
        gamma=1.0,
        gae_lambda=0.995,
        amp_dtype=amp_dt,
    )
    assert batch is not None
    t_rollout = time.perf_counter() - t0

    t1 = time.perf_counter()
    upd = ppo_update_step(model, opt, batch, adapter, tcfg, dev, rank=0, world_size=1)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t_update = time.perf_counter() - t1

    total_s = max(1e-6, t_rollout + t_update)
    n_dec = float(len(batch.actions))
    dps = n_dec / total_s
    peak_mib = float(torch.cuda.max_memory_allocated(dev) / (1024.0**2)) if dev.type == "cuda" else 0.0

    return {
        "n_games": int(n_games),
        "threads": int(threads),
        "precision": precision,
        "compile": bool(use_compile),
        "decisions": int(n_dec),
        "rollout_s": round(t_rollout, 3),
        "update_s": round(t_update, 3),
        "decisions_per_sec": round(dps, 1),
        "est_hours_per_310m_stage": round(_STAGE_DECISIONS / max(1.0, dps) / 3600.0, 2),
        "peak_vram_mib": round(peak_mib, 1),
        "max_logit_diff_vs_fp32": round(max_logit_diff, 6),
        "first_mb_ratio_max_err": round(upd["first_mb_ratio_max_err"], 6),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark TavernGym + EntityTransformer PPO throughput")
    ap.add_argument("--model-cfg", required=True)
    ap.add_argument("--games", default="64,128,256")
    ap.add_argument("--threads", default="8,16")
    ap.add_argument("--target-decisions", type=int, default=8192)
    ap.add_argument("--test-amp", action="store_true")
    ap.add_argument("--test-compile", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    model_cfg = ModelConfig.from_yaml(args.model_cfg)
    dev = torch.device(args.device)
    games_list = [int(x) for x in args.games.split(",") if x.strip()]
    threads_list = [int(x) for x in args.threads.split(",") if x.strip()]
    modes: list[tuple[str, bool]] = [("fp32", False)]
    if args.test_amp:
        modes.append(("amp_bf16", False))
    if args.test_compile:
        modes.append(("amp_bf16" if args.test_amp else "fp32", True))

    rows = []
    for ng in games_list:
        for th in threads_list:
            for prec, comp in modes:
                row = benchmark_config(
                    model_cfg=model_cfg,
                    n_games=ng,
                    threads=th,
                    target_decisions=args.target_decisions,
                    precision=prec,
                    use_compile=comp,
                    device=dev,
                )
                rows.append(row)
                print(json.dumps(row))

    best = max(rows, key=lambda r: float(r["decisions_per_sec"]))
    print("\nRecommended best single-GPU config:", json.dumps(best, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps({"results": rows, "best": best}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
