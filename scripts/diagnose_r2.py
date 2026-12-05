#!/usr/bin/env python3
"""Zero-training R2 dual-readout (scalar vs placement) and E3 / Policy-Map diagnostic (Stage 2B Task 1).

Evaluates one or more checkpoints on TavernBench `network` mode under both `value_readout="scalar"`
and `value_readout="placement"`, inspects `E3` items in detail, and tests whether summing masked
action probabilities over actions mapped to the same answer string changes Policy-Map (`D2/D4/N1/N2`)
accuracy relative to single-action argmax.

Usage:
  python scripts/diagnose_r2.py --ckpts S-200=path1.pt,L-600=path2.pt --out runs/stage2b_diag/r2
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import torch
import torch.nn.functional as F

from autotavern_rl import artifact_sync
from autotavern_rl.arena import load_policy
from autotavern_rl.eval_bench import (
    POLICY_MAP,
    _load_tavernbench_modules,
    _observe_game,
    evaluate_tavernbench,
)
from autotavern_rl.provenance import build_manifest, write_manifest

_LABEL_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def _parse_ckpts(raw: str) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise SystemExit(f"diagnose_r2: --ckpts items must be LABEL=PATH (got {part!r})")
        label, path_str = part.split("=", 1)
        label = label.strip()
        if not _LABEL_RE.fullmatch(label) or label.startswith("."):
            raise SystemExit(f"diagnose_r2: invalid label {label!r}")
        if label in seen:
            raise SystemExit(f"diagnose_r2: duplicate label {label!r}")
        seen.add(label)
        out.append((label, Path(path_str.strip())))
    if not out:
        raise SystemExit("diagnose_r2: --ckpts must provide at least one LABEL=PATH")
    return out


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@torch.no_grad()
def _analyze_policy_map_multi_action(
    model: Any,
    adapter: Any,
    bench_root: Path,
    device: torch.device,
    *,
    split: str = "eval",
    max_per_scenario: int | None = None,
) -> dict[str, Any]:
    """Compare single-action argmax vs summing masked probabilities over actions sharing an answer."""
    tb_engine, tb_score = _load_tavernbench_modules(bench_root)
    set_dir = bench_root / "data" / split
    labels = {
        json.loads(line)["id"]: json.loads(line)
        for line in (set_dir / "labels.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    states = [
        json.loads(line)
        for line in gzip.open(set_dir / "states.jsonl.gz", "rt", encoding="utf-8")
        if line.strip()
    ]

    sc_counts: dict[str, int] = defaultdict(int)
    by_scenario: dict[str, dict[str, int]] = {}
    n_tasks = 0
    n_legal_tasks = 0
    n_all_illegal = 0
    n_dup = 0
    argmax_correct = 0
    probsum_correct = 0
    n_disagree = 0
    disagreements: list[dict[str, Any]] = []

    raw_model = model.module if hasattr(model, "module") else model
    raw_model.eval()

    for st_row in states:
        tid = str(st_row["id"])
        sc = tid.split("-")[0]
        if sc not in POLICY_MAP or "map" not in st_row:
            continue
        if max_per_scenario is not None and sc_counts[sc] >= max_per_scenario:
            continue
        sc_counts[sc] += 1
        n_tasks += 1

        seat = int(st_row.get("seat", 0))
        g = tb_engine.from_state(st_row["state"])
        batch, mask_t, mask_np = _observe_game(g, seat, adapter, device)
        logits, _, _ = raw_model(batch, mask_t)
        logits_1d = logits[0].float()
        legal_mask = torch.from_numpy(mask_np).to(logits_1d.device)
        if bool(legal_mask.any()):
            masked = logits_1d.masked_fill(~legal_mask, float("-inf"))
            probs_np = F.softmax(masked, dim=-1).cpu().numpy()
        else:
            probs_np = torch.zeros_like(logits_1d).cpu().numpy()
        logits_np = logits_1d.cpu().numpy()

        ans_to_actions: dict[str, list[int]] = defaultdict(list)
        ans_prob: dict[str, float] = defaultdict(float)
        best_a = None
        best_score = -1e30
        n_legal_mapped = 0
        for a_str, ans_val in st_row["map"].items():
            a_idx = int(a_str)
            ans_key = json.dumps(ans_val, sort_keys=True)
            ans_to_actions[ans_key].append(a_idx)
            is_legal = bool(mask_np[a_idx])
            if is_legal:
                n_legal_mapped += 1
                score = float(logits_np[a_idx])
                ans_prob[ans_key] += float(probs_np[a_idx])
                if score > best_score:
                    best_score = score
                    best_a = a_str

        has_dup = any(len(v) > 1 for v in ans_to_actions.values())
        if has_dup:
            n_dup += 1

        sb = by_scenario.setdefault(
            sc, {"n": 0, "n_legal_tasks": 0, "n_all_illegal": 0, "n_dup": 0, "argmax_correct": 0, "probsum_correct": 0, "n_disagree": 0}
        )
        sb["n"] += 1
        sb["n_dup"] += int(has_dup)

        if n_legal_mapped == 0 or best_a is None:
            n_all_illegal += 1
            sb["n_all_illegal"] += 1
            continue

        n_legal_tasks += 1
        sb["n_legal_tasks"] += 1
        argmax_ans = st_row["map"][best_a]
        best_prob_key = max(ans_prob.items(), key=lambda kv: kv[1])[0]
        probsum_ans = json.loads(best_prob_key)

        lbl = labels[tid]
        row_argmax = {"id": tid, "response": json.dumps({"answer": argmax_ans}), "error": None}
        row_probsum = {"id": tid, "response": json.dumps({"answer": probsum_ans}), "error": None}
        ok_argmax = bool(tb_score.score_answer(lbl, row_argmax)[0])
        ok_probsum = bool(tb_score.score_answer(lbl, row_probsum)[0])
        argmax_correct += int(ok_argmax)
        probsum_correct += int(ok_probsum)

        sb["argmax_correct"] += int(ok_argmax)
        sb["probsum_correct"] += int(ok_probsum)

        if argmax_ans != probsum_ans:
            n_disagree += 1
            sb["n_disagree"] += 1
            disagreements.append(
                {
                    "id": tid,
                    "scenario": sc,
                    "argmax_answer": argmax_ans,
                    "probsum_answer": probsum_ans,
                    "argmax_correct": ok_argmax,
                    "probsum_correct": ok_probsum,
                }
            )

    return {
        "n_tasks": n_tasks,
        "n_legal_tasks": n_legal_tasks,
        "n_all_illegal": n_all_illegal,
        "n_with_duplicate_answers": n_dup,
        "argmax_correct": argmax_correct,
        "probsum_correct": probsum_correct,
        "n_disagree": n_disagree,
        "by_scenario": by_scenario,
        "disagreements": disagreements,
    }


def run_diagnose_r2(
    ckpts: list[tuple[str, Path]],
    bench_root: Path,
    out_dir: Path,
    *,
    max_per_scenario: int | None = None,
    device_str: str | None = None,
    push_run: str | None = None,
) -> tuple[dict[str, Any], bool | None]:
    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir.mkdir(parents=True, exist_ok=True)

    models_out: dict[str, Any] = {}
    for label, ckpt_path in ckpts:
        model, adapter, info = load_policy(ckpt_path, device)
        scalar_items_p = out_dir / f"{label}_scalar_items.jsonl"
        place_items_p = out_dir / f"{label}_placement_items.jsonl"

        res_scalar = evaluate_tavernbench(
            model,
            adapter,
            bench_root,
            device=device,
            max_per_scenario=max_per_scenario,
            mode="network",
            value_readout="scalar",
            out_items=scalar_items_p,
        )
        res_place = evaluate_tavernbench(
            model,
            adapter,
            bench_root,
            device=device,
            max_per_scenario=max_per_scenario,
            mode="network",
            value_readout="placement",
            out_items=place_items_p,
        )

        s_items = {r["id"]: r for r in _read_jsonl(scalar_items_p)}
        p_items = {r["id"]: r for r in _read_jsonl(place_items_p)}
        e3_ids = sorted(tid for tid, rec in s_items.items() if rec.get("scenario") == "E3")
        e3_items = [
            {
                "id": tid,
                "scalar": s_items[tid],
                "placement": p_items.get(tid),
            }
            for tid in e3_ids
        ]

        pm_multi = _analyze_policy_map_multi_action(
            model, adapter, bench_root, device, max_per_scenario=max_per_scenario
        )

        vr_scalar = res_scalar["groups"]["value_rank"]
        vr_place = res_place["groups"]["value_rank"]
        models_out[label] = {
            "ckpt_name": info["ckpt_name"],
            "text_emb": info["text_emb"],
            "scalar": {
                "decision_accuracy": res_scalar["decision_accuracy"],
                "full_play_accuracy": res_scalar["full_play_accuracy"],
                "groups": res_scalar["groups"],
                "by_scenario": res_scalar["by_scenario"],
                "fallback_count": res_scalar["fallback_count"],
            },
            "placement": {
                "decision_accuracy": res_place["decision_accuracy"],
                "full_play_accuracy": res_place["full_play_accuracy"],
                "groups": res_place["groups"],
                "by_scenario": res_place["by_scenario"],
                "fallback_count": res_place["fallback_count"],
            },
            "value_rank_delta_placement_minus_scalar": {
                "correct_diff": int(vr_place["correct"] - vr_scalar["correct"]),
                "acc_diff": float(vr_place["acc"] - vr_scalar["acc"]),
            },
            "e3_items": e3_items,
            "policy_map_multi_action": pm_multi,
            "manifest": build_manifest(
                kind="diagnose_r2",
                model_cfg=model.cfg,
                train_cfg=None,
                model=model,
                seedset=None,
                n_gpus=1 if device.type == "cuda" else 0,
                extra={"label": label, "ckpt_name": ckpt_path.name},
            ),
        }
        print(
            f"[diagnose_r2] {label}: VR scalar={vr_scalar['correct']}/{vr_scalar['n']} ({vr_scalar['acc']*100:.1f}%) "
            f"vs placement={vr_place['correct']}/{vr_place['n']} ({vr_place['acc']*100:.1f}%) | "
            f"PM argmax={pm_multi['argmax_correct']}/{pm_multi['n_tasks']} vs probsum={pm_multi['probsum_correct']}/{pm_multi['n_tasks']} "
            f"(dup={pm_multi['n_with_duplicate_answers']}, disagree={pm_multi['n_disagree']})",
            flush=True,
        )

    report = {
        "schema_version": 1,
        "device": str(device),
        "max_per_scenario": max_per_scenario,
        "models": models_out,
    }
    report_path = out_dir / "r2_dual_readout.json"
    write_manifest(report_path, report)
    print(f"[diagnose_r2] wrote {report_path.name}", flush=True)

    upload_ok: bool | None = None
    if push_run:
        if not artifact_sync.is_configured():
            print(
                f"[diagnose_r2] ERROR: --push-run {push_run!r} requested but VPS upload is not configured "
                f"(local report kept in {out_dir})",
                file=sys.stderr,
                flush=True,
            )
            upload_ok = False
        else:
            upload_ok = bool(artifact_sync.upload_file(report_path, push_run, "diagnose", remote_name="r2_dual_readout.json"))
            if upload_ok:
                print(f"[diagnose_r2] upload {push_run}/diagnose/r2_dual_readout.json: OK", flush=True)
            else:
                print(
                    f"[diagnose_r2] ERROR: upload {push_run}/diagnose/r2_dual_readout.json FAILED",
                    file=sys.stderr,
                    flush=True,
                )
    return report, upload_ok


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Zero-training R2 scalar vs placement readout and E3/Policy-Map diagnostic")
    ap.add_argument("--ckpts", required=True, help="Comma-separated LABEL=PATH entries")
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--bench-root", default=os.environ.get("AUTOTAVERN_BENCH_ROOT"), help="TavernBench directory")
    ap.add_argument("--max-per-scenario", type=int, default=None, help="Smoke only; default = all 288 tasks")
    ap.add_argument("--device", default=None, help="Device override (cpu / cuda)")
    ap.add_argument("--push-run", default=None, help="Upload r2_dual_readout.json to VPS under this run (diagnose)")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.bench_root:
        raise SystemExit("diagnose_r2: set --bench-root or AUTOTAVERN_BENCH_ROOT")
    ckpts = _parse_ckpts(args.ckpts)
    _, upload_ok = run_diagnose_r2(
        ckpts=ckpts,
        bench_root=Path(args.bench_root),
        out_dir=Path(args.out),
        max_per_scenario=args.max_per_scenario,
        device_str=args.device,
        push_run=args.push_run,
    )
    if args.push_run and not upload_ok:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
