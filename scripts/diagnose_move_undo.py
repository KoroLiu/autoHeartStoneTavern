#!/usr/bin/env python3
"""Zero-training-cost paired A/B diagnostic for Stage 2D Mechanism A (`no_immediate_move_undo`).

Compares a frozen checkpoint (e.g. Stage 2C step 800) on identical paired seeds under:
  - Control:   original ActionFilter (`no_immediate_move_undo=False`)
  - Treatment: immediate board-restoring Move undo blocked (`no_immediate_move_undo=True`)

Reports paired placement diff + 95% bootstrap CI, Turn 8/10/12 survival, Turn 10/12 `move_undo`
reduction, `decisions_per_game` reduction, and per-family `filter_hits` breakdown.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch

from autotavern_rl import artifact_sync
from autotavern_rl.arena import load_policy
from autotavern_rl.eval_r1 import compare_r1, evaluate_r1
from autotavern_rl.firestone_curves import load_curves
from autotavern_rl.stats import SEEDSET_ACCEPT, SEEDSET_FINAL, SEEDSET_SELECT, SEEDSET_SMOKE

SEEDSETS = {
    "select": SEEDSET_SELECT,
    "accept": SEEDSET_ACCEPT,
    "smoke": SEEDSET_SMOKE,
    "final": SEEDSET_FINAL,
}


def _pct_change(old: float | None, new: float | None) -> float | None:
    if old is None or new is None or old == 0.0:
        return None
    return round((new - old) / old * 100.0, 2)


def _diag_mean(row: dict[str, Any], key: str) -> float | None:
    sub = row.get(key)
    if not isinstance(sub, dict):
        return None
    val = sub.get("mean")
    return float(val) if val is not None else None


def _turn_diag_snapshot(diag: dict[str, Any], turns: tuple[int, ...] = (5, 8, 10, 12)) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for t in turns:
        row = diag.get(str(t))
        if not isinstance(row, dict):
            continue
        tier_m = _diag_mean(row, "tier")
        bs_m = _diag_mean(row, "board_stats")
        act_m = _diag_mean(row, "actions_this_turn")
        undo_m = _diag_mean(row, "move_undo")
        out[str(t)] = {
            "n_alive_obs": int(row.get("n") or 0),
            "tier": round(tier_m, 3) if tier_m is not None else None,
            "board_stats": round(bs_m, 1) if bs_m is not None else None,
            "actions_this_turn": round(act_m, 2) if act_m is not None else None,
            "move_undo": round(undo_m, 4) if undo_m is not None else None,
        }
    return out


def run_paired_diagnostic(
    ckpt_path: Path,
    *,
    library_path: Path | None,
    curves_path: Path | None,
    tier: str = "T4",
    decoding: str = "greedy",
    n_games: int = 128,
    seedset: int = SEEDSET_SELECT,
    device: torch.device = torch.device("cpu"),
    threads: int = 8,
) -> dict[str, Any]:
    model, adapter, _ = load_policy(ckpt_path, device=device)
    curves = None
    curve_source = None
    if tier != "T0":
        if library_path is None or curves_path is None:
            raise ValueError(f"tier {tier} requires --library and --curves")
        curves, curve_meta = load_curves(curves_path)
        curve_source = str(curve_meta.get("curve_source") or curves_path.stem)

    condition = f"diag_move_undo_{tier}_{decoding}_{n_games}"
    with tempfile.TemporaryDirectory(prefix="diag_move_undo_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        ctrl_games = tmp_root / "ctrl_games.jsonl"
        treat_games = tmp_root / "treat_games.jsonl"

        ctrl_res = evaluate_r1(
            model,
            adapter,
            tier=tier,
            library_path=library_path,
            curves=curves,
            n_games=n_games,
            seedset=seedset,
            decoding=decoding,
            device=device,
            threads=threads,
            out_games=ctrl_games,
            curve_source=curve_source,
            condition=condition,
            no_immediate_move_undo_override=False,
        )
        treat_res = evaluate_r1(
            model,
            adapter,
            tier=tier,
            library_path=library_path,
            curves=curves,
            n_games=n_games,
            seedset=seedset,
            decoding=decoding,
            device=device,
            threads=threads,
            out_games=treat_games,
            curve_source=curve_source,
            condition=condition,
            no_immediate_move_undo_override=True,
        )
        # compare_r1(A, B) computes A - B; negative means treatment (A) placed better than control (B).
        paired = compare_r1(treat_games, ctrl_games)

    ctrl_diag = ctrl_res.get("diag") or {}
    treat_diag = treat_res.get("diag") or {}
    ctrl_turns = _turn_diag_snapshot(ctrl_diag)
    treat_turns = _turn_diag_snapshot(treat_diag)
    ctrl_dpg = ctrl_res.get("decisions_per_game")
    treat_dpg = treat_res.get("decisions_per_game")
    t10_ctrl_u = _diag_mean(ctrl_diag.get("10") or {}, "move_undo")
    t10_treat_u = _diag_mean(treat_diag.get("10") or {}, "move_undo")
    t12_ctrl_u = _diag_mean(ctrl_diag.get("12") or {}, "move_undo")
    t12_treat_u = _diag_mean(treat_diag.get("12") or {}, "move_undo")

    return {
        "ckpt_name": ckpt_path.name,
        "tier": tier,
        "decoding": decoding,
        "n_games": int(n_games),
        "seedset": int(seedset),
        "control": {
            "avg_placement": ctrl_res.get("avg_placement"),
            "top1": ctrl_res.get("top1"),
            "top4": ctrl_res.get("top4"),
            "truncated": ctrl_res.get("truncated"),
            "fuse": ctrl_res.get("fuse"),
            "decisions_per_game": round(float(ctrl_dpg), 2) if ctrl_dpg is not None else None,
            "filter_hits": ctrl_res.get("filter_hits"),
            "key_turns": ctrl_turns,
            "wall_s": round(float((ctrl_res.get("timing") or {}).get("wall_s") or 0.0), 2),
        },
        "treatment_no_immediate_move_undo": {
            "avg_placement": treat_res.get("avg_placement"),
            "top1": treat_res.get("top1"),
            "top4": treat_res.get("top4"),
            "truncated": treat_res.get("truncated"),
            "fuse": treat_res.get("fuse"),
            "decisions_per_game": round(float(treat_dpg), 2) if treat_dpg is not None else None,
            "filter_hits": treat_res.get("filter_hits"),
            "key_turns": treat_turns,
            "wall_s": round(float((treat_res.get("timing") or {}).get("wall_s") or 0.0), 2),
        },
        "paired_diff_treat_minus_ctrl": {
            "mean": paired.get("mean_diff"),
            "lo": paired.get("lo"),
            "hi": paired.get("hi"),
            "n": paired.get("n"),
            "dropped": paired.get("dropped"),
        },
        "efficiency_deltas_pct": {
            "decisions_per_game_pct": _pct_change(ctrl_dpg, treat_dpg),
            "turn10_move_undo_pct": _pct_change(t10_ctrl_u, t10_treat_u),
            "turn12_move_undo_pct": _pct_change(t12_ctrl_u, t12_treat_u),
        },
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Paired A/B offline diagnostic for ActionFilter no_immediate_move_undo")
    ap.add_argument("--ckpt", required=True, help="Frozen checkpoint (.pt) to diagnose")
    ap.add_argument("--library", default=None, help="Exam library .jsonl.gz (required for T1-T4)")
    ap.add_argument("--curves", default=None, help="Calibrated tier curves JSON (required for T1-T4)")
    ap.add_argument("--tier", default="T4", choices=("T0", "T1", "T2", "T3", "T4"))
    ap.add_argument("--decoding", default="greedy", choices=("greedy", "sample"))
    ap.add_argument("--n-games", type=int, default=128)
    ap.add_argument("--seedset", default="select", choices=tuple(SEEDSETS))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--out", default=None, help="Optional output JSON file path")
    ap.add_argument("--push-run", default=None, help="Optional VPS run name to upload --out JSON under evals")
    args = ap.parse_args(argv)

    seedset_val = SEEDSETS[args.seedset]
    report = run_paired_diagnostic(
        Path(args.ckpt),
        library_path=Path(args.library) if args.library else None,
        curves_path=Path(args.curves) if args.curves else None,
        tier=args.tier,
        decoding=args.decoding,
        n_games=args.n_games,
        seedset=seedset_val,
        device=torch.device(args.device),
        threads=args.threads,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.parent / f".{out_p.name}.{os.getpid()}.tmp"
        tmp.write_text(rendered, encoding="utf-8")
        os.replace(tmp, out_p)
        print(f"[diagnose_move_undo] Wrote report: {out_p}", flush=True)
        if args.push_run and artifact_sync.is_configured():
            ok = artifact_sync.upload_file(out_p, run=args.push_run, category="evals")
            print(f"[diagnose_move_undo] VPS upload ({args.push_run}/evals/{out_p.name}): {ok}", flush=True)
    print(rendered, flush=True)


if __name__ == "__main__":
    main()
