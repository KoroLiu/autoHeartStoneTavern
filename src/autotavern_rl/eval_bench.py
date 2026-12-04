"""Official TavernBench 30-scenario policy evaluator and 1v7 scripted-bot benchmark."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import taverngym

from autotavern_rl.action_filter import ActionFilter
from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.env_runner import EnvRunner
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig
from autotavern_rl.obs_adapter import ObsAdapter
from autotavern_rl.watchdog import compute_action_fracs

_COMBAT_SCENARIOS = frozenset({"B1", "B2", "B3", "B4", "B5", "B6", "R2"})


def _load_tavernbench_modules(bench_root: Path):
    root_str = str(bench_root.resolve())
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    from tavernbench import engine as tb_engine
    from tavernbench import score as tb_score

    return tb_engine, tb_score


def _observe_game(g: taverngym.Game, seat: int, adapter: ObsAdapter, device: torch.device):
    f_bytes, c_bytes = g.observe(seat)
    m_bytes = g.legal_mask(seat)
    f = np.frombuffer(f_bytes, dtype="<f4").reshape(1, taverngym.OBS_FLOATS).copy()
    c = np.frombuffer(c_bytes, dtype="<i4").reshape(1, taverngym.OBS_CARDS).copy()
    m = np.frombuffer(m_bytes, dtype=np.uint8).reshape(1, taverngym.N_ACTIONS).astype(bool)
    batch = adapter.encode_batch(f, c, device=device)
    mask_t = torch.from_numpy(m).to(device)
    return batch, mask_t, m[0]


@torch.no_grad()
def _state_value(
    model: EntityTransformerPolicy,
    g: taverngym.Game,
    seat: int,
    adapter: ObsAdapter,
    device: torch.device,
) -> float:
    batch, mask_t, _ = _observe_game(g, seat, adapter, device)
    _, val, _ = model(batch, mask_t)
    return float(val.item())


@torch.no_grad()
def _answer_state_task(
    sc: str,
    st_row: dict,
    model: EntityTransformerPolicy,
    adapter: ObsAdapter,
    device: torch.device,
    tb_engine,
    combat_rollouts: int = 256,
) -> dict:
    """Answer one state-backed TavernBench play task matching our verified 5-family spike."""
    # Family 1: Action Map (D2, D4, N1, N2)
    if "map" in st_row:
        seat = int(st_row.get("seat", 0))
        g = tb_engine.from_state(st_row["state"])
        batch, mask_t, mask_np = _observe_game(g, seat, adapter, device)
        logits, _, _ = model(batch, mask_t)
        logits_np = logits[0].cpu().numpy()
        best_a = None
        best_score = -1e30
        for a_str in st_row["map"]:
            a_idx = int(a_str)
            score = float(logits_np[a_idx]) if mask_np[a_idx] else -1e20
            if score > best_score:
                best_score = score
                best_a = a_str
        return {"answer": st_row["map"][best_a]}

    # Family 2: Candidate States (D1 hero select)
    if "states" in st_row:
        best_i = 0
        best_v = -1e30
        for i, s_json in enumerate(st_row["states"]):
            g = tb_engine.from_state(s_json)
            v = _state_value(model, g, 0, adapter, device)
            if v > best_v:
                best_v = v
                best_i = i
        return {"answer": st_row["answers"][best_i]}

    # Family 3: Option Action Sequences (D3, D5, E3, O1-O5, T1-T5)
    if "options" in st_row:
        base_g = tb_engine.from_state(st_row["state"])
        best_ans = st_row["options"][0]["answer"]
        best_v = -1e30
        for opt in st_row["options"]:
            g_copy = base_g.copy()
            ok = tb_engine.apply_ops(g_copy, opt["ops"])
            if not ok:
                continue
            v = _state_value(model, g_copy, 0, adapter, device)
            if v > best_v:
                best_v = v
                best_ans = opt["answer"]
        return {"answer": best_ans}

    # Family 4: Board Permutations (P1-P5)
    if "perms" in st_row:
        base_state = json.loads(st_row["state"])
        orig_board = list(base_state["players"][0]["board"])
        best_i = 0
        best_v = -1e30
        for i, perm in enumerate(st_row["perms"]):
            st_copy = json.loads(st_row["state"])
            st_copy["players"][0]["board"] = [orig_board[idx] for idx in perm]
            g = tb_engine.from_state(json.dumps(st_copy))
            v = _state_value(model, g, 0, adapter, device)
            if v > best_v:
                best_v = v
                best_i = i
        return {"answer": st_row["answers"][best_i]}

    # Family 5: Combat Outcome Prediction (B1-B6, R2) using simulator combat preview
    g = tb_engine.from_state(st_row["state"])
    if sc == "B1":
        me_len = len(tb_engine.me(g, 0)["board"])
        opp_len = len(tb_engine.me(g, 1)["board"])
        ans = "you" if me_len > opp_len else ("opponent" if opp_len > me_len else "random")
        return {"answer": ans}

    pv = tb_engine.preview(g, a=0, b=1, n=combat_rollouts)
    if sc in ("B3", "B6"):
        return {
            "win": round(pv["win"], 4),
            "tie": round(pv["tie"], 4),
            "loss": round(pv["loss"], 4),
        }
    if sc in ("B2", "R2"):
        ans = max(("win", "tie", "loss"), key=lambda k: pv[k])
        return {"answer": ans}
    if sc == "B4":
        return {"answer": round(pv["dmg_taken"], 3)}
    if sc == "B5":
        r = tb_engine.dbg(g, cmd="combat_preview", a=0, b=1, n=combat_rollouts, details=True)
        trials = r.get("trials") or []
        lethal_rate = sum(1 for t in trials if t.get("lethal_loss")) / max(1, len(trials))
        return {"answer": round(lethal_rate, 4)}

    raise ValueError(f"Unsupported TavernBench scenario: {sc}")


@torch.no_grad()
def evaluate_tavernbench(
    model: EntityTransformerPolicy,
    adapter: ObsAdapter,
    bench_root: Path,
    split: str = "eval",
    out_answers: Path | None = None,
    device: torch.device = torch.device("cpu"),
    max_per_scenario: int | None = None,
    combat_rollouts: int = 256,
) -> dict[str, float]:
    """Evaluate policy on TavernBench state-backed play tasks and score via official `tavernbench.score`."""
    tb_engine, tb_score = _load_tavernbench_modules(bench_root)
    set_dir = bench_root / "data" / split
    labels = {
        json.loads(l)["id"]: json.loads(l)
        for l in open(set_dir / "labels.jsonl", encoding="utf-8")
        if l.strip()
    }
    states = [
        json.loads(l)
        for l in gzip.open(set_dir / "states.jsonl.gz", "rt", encoding="utf-8")
        if l.strip()
    ]

    raw_model = model.module if hasattr(model, "module") else model
    was_training = raw_model.training
    raw_model.eval()

    sc_counts: dict[str, int] = defaultdict(int)
    sc_correct: dict[str, int] = defaultdict(int)
    sc_graded: dict[str, float] = defaultdict(float)
    rows: list[dict] = []
    decision_correct = 0
    decision_graded = 0.0
    decision_n = 0
    combat_correct = 0
    combat_graded = 0.0
    combat_n = 0

    try:
        for st_row in states:
            tid = st_row["id"]
            sc = tid.split("-")[0]
            if max_per_scenario is not None and sc_counts[sc] >= max_per_scenario:
                continue
            sc_counts[sc] += 1

            t0 = time.perf_counter()
            ans_obj = _answer_state_task(sc, st_row, raw_model, adapter, device, tb_engine, combat_rollouts)
            dt = time.perf_counter() - t0
            row = {
                "id": tid,
                "model": "autotavern_rl",
                "response": json.dumps(ans_obj),
                "error": None,
                "latency_s": round(dt, 4),
            }
            rows.append(row)

            ok, graded = tb_score.score_answer(labels[tid], row)
            sc_correct[sc] += ok
            sc_graded[sc] += graded
            if sc in _COMBAT_SCENARIOS:
                combat_correct += ok
                combat_graded += graded
                combat_n += 1
            else:
                decision_correct += ok
                decision_graded += graded
                decision_n += 1
    finally:
        if was_training:
            raw_model.train()

    if out_answers is not None:
        out_answers.parent.mkdir(parents=True, exist_ok=True)
        with open(out_answers, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    by_scenario = {sc: sc_correct[sc] / sc_counts[sc] for sc in sorted(sc_counts)}
    by_scenario_graded = {sc: sc_graded[sc] / sc_counts[sc] for sc in sorted(sc_counts)}
    dec_scs = [sc for sc in by_scenario if sc not in _COMBAT_SCENARIOS]
    cmb_scs = [sc for sc in by_scenario if sc in _COMBAT_SCENARIOS]
    total_n = max(1, decision_n + combat_n)

    return {
        "decision_accuracy": sum(by_scenario[sc] for sc in dec_scs) / max(1, len(dec_scs)),
        "decision_graded": sum(by_scenario_graded[sc] for sc in dec_scs) / max(1, len(dec_scs)),
        "decision_tasks": float(decision_n),
        "combat_accuracy": sum(by_scenario[sc] for sc in cmb_scs) / max(1, len(cmb_scs)),
        "combat_graded": sum(by_scenario_graded[sc] for sc in cmb_scs) / max(1, len(cmb_scs)),
        "combat_tasks": float(combat_n),
        "full_play_accuracy": sum(by_scenario.values()) / max(1, len(by_scenario)),
        "full_play_graded": sum(by_scenario_graded.values()) / max(1, len(by_scenario_graded)),
        "micro_full_play_accuracy": (decision_correct + combat_correct) / total_n,
        "by_scenario": by_scenario,
    }


@torch.no_grad()
def evaluate_vs_bots(
    model: EntityTransformerPolicy,
    adapter: ObsAdapter,
    n_games: int = 200,
    seed: int = 10_000,
    threads: int = 4,
    device: torch.device = torch.device("cpu"),
    deterministic: bool = True,
    max_actions_per_turn: int = 60,
) -> dict[str, Any]:
    """Evaluate greedy/stochastic policy against 7 scripted bots over `n_games` complete games.

    Includes a per-turn action cap for greedy evaluation: if a deterministic policy executes
    `max_actions_per_turn` actions without ending its turn (e.g., an untrained model oscillating
    between Move(0,1)/Move(1,0) or Freeze), it forces EndTurn (action 0) when legal.
    """
    raw_model = model.module if hasattr(model, "module") else model
    was_training = raw_model.training
    raw_model.eval()

    runner = EnvRunner(n_games=n_games, seed=seed, threads=threads, controlled=(0,))
    env = runner.make_wave_env()
    action_filter = ActionFilter.from_model(env.n_slots, raw_model)
    slot_done = np.zeros(env.n_slots, dtype=bool)
    turn_action_count = np.zeros(env.n_slots, dtype=np.int64)
    placements_out: list[int] = []
    actions_taken: list[np.ndarray] = []
    truncated = 0

    try:
        obs = env.observe()
        while not slot_done.all():
            ready = obs["ready"]
            active = np.flatnonzero(ready & ~slot_done)
            acts = np.zeros(env.n_slots, dtype=np.int64)
            tail = np.flatnonzero(ready & slot_done)
            if len(tail) > 0:
                acts[tail] = obs["action_mask"][tail].argmax(axis=1)
            if len(active) > 0:
                f_act = obs["features"][active]
                m_act = action_filter.apply(f_act, obs["action_mask"][active], active)
                batch_t = adapter.encode_batch(f_act, obs["cards"][active], device=device)
                mask_t = torch.from_numpy(m_act).to(device, non_blocking=True)
                act_t, _, _ = raw_model.act(batch_t, mask_t, deterministic=deterministic)
                act_np = act_t.cpu().numpy()
                if deterministic:
                    for k, s in enumerate(active):
                        a = int(act_np[k])
                        if a == 0:
                            turn_action_count[s] = 0
                        else:
                            turn_action_count[s] += 1
                            if turn_action_count[s] >= max_actions_per_turn and m_act[k, 0]:
                                a = 0
                                turn_action_count[s] = 0
                        act_np[k] = a
                action_filter.record(active, act_np)
                acts[active] = act_np
                actions_taken.append(act_np.copy())
            _, dones, info = env.step(acts)
            newly_done = np.flatnonzero(dones & ~slot_done)
            for s in newly_done:
                slot_done[s] = True
                pl = int(info["placement"][s])
                if pl == 0:
                    truncated += 1
                else:
                    placements_out.append(pl)
            obs = env.observe()
    finally:
        if was_training:
            raw_model.train()

    valid = max(1, len(placements_out))
    total_games = max(1, len(placements_out) + truncated)
    all_acts = np.concatenate(actions_taken) if actions_taken else np.zeros(0, dtype=np.int64)
    return {
        "completed_games": float(len(placements_out) + truncated),
        "avg_placement": float(np.mean(placements_out)) if placements_out else 4.5,
        "top1_rate": float(sum(p == 1 for p in placements_out)) / valid,
        "top4_rate": float(sum(p <= 4 for p in placements_out)) / valid,
        "truncated_game_rate": float(truncated) / total_games,
        "decisions_per_game": float(len(all_acts)) / total_games,
        "action_fracs": compute_action_fracs(all_acts),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate a checkpoint on TavernBench and 1v7 bots")
    ap.add_argument("--model-cfg", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--text-emb-cache", default=None)
    ap.add_argument("--bench-root", default=None)
    ap.add_argument("--split", default="eval")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--bot-games", type=int, default=200)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--compare-stochastic", action="store_true", help="Also evaluate stochastic sampling vs bots")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    model_cfg = ModelConfig.from_yaml(args.model_cfg)
    adapter = ObsAdapter(taverngym.layout())
    static_meta, text_emb = load_or_build_card_tables(
        Path(args.text_emb_cache) if args.text_emb_cache else None,
        use_text_emb=model_cfg.use_text_emb,
        text_emb_dim=model_cfg.text_emb_dim,
    )
    model = EntityTransformerPolicy(model_cfg, adapter.dims, static_meta, text_emb).to(device)
    if args.ckpt:
        state = torch.load(args.ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"] if "model" in state else state)

    res: dict[str, Any] = {
        "vs_bots": evaluate_vs_bots(
            model, adapter, n_games=args.bot_games, threads=args.threads, device=device, deterministic=True
        )
    }
    if args.compare_stochastic:
        res["vs_bots_stochastic"] = evaluate_vs_bots(
            model, adapter, n_games=args.bot_games, threads=args.threads, device=device, deterministic=False
        )
    if args.bench_root:
        out_ans = Path(args.out_json).with_suffix(".answers.jsonl") if args.out_json else None
        res["tavernbench"] = evaluate_tavernbench(
            model, adapter, Path(args.bench_root), split=args.split, out_answers=out_ans, device=device
        )
    print(json.dumps(res, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
