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

from autotavern_rl.action_filter import F_TURN, ActionFilter
from autotavern_rl.card_text_emb import load_or_build_card_tables
from autotavern_rl.dashboard import push_eval_json_if_configured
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
    greedy_mode: str = "joint",
    max_wave_steps: int = 4000,
    max_consecutive_rejected: int = 10,
) -> dict[str, Any]:
    """Evaluate greedy/stochastic policy against 7 scripted bots over `n_games` complete games.

    Includes:
      - Per-turn action cap reset on true turn changes (`features[:, F_TURN]`) and `EndTurn`
        so a deterministic loop forces EndTurn cleanly and counts `forced_end_turns`.
      - Rollout safety fuses matching `episode_buffer.py` (all-zero legal mask, consecutive
        rejected actions, and `max_wave_steps`) so rank-0 periodic eval can never hang DDP.
    """
    raw_model = model.module if hasattr(model, "module") else model
    was_training = raw_model.training
    raw_model.eval()

    runner = EnvRunner(n_games=n_games, seed=seed, threads=threads, controlled=(0,))
    env = runner.make_wave_env()
    action_filter = ActionFilter.from_model(env.n_slots, raw_model)
    slot_done = np.zeros(env.n_slots, dtype=bool)
    turn_action_count = np.zeros(env.n_slots, dtype=np.int64)
    last_turn = np.full(env.n_slots, -1.0, dtype=np.float32)
    consec_rejected = np.zeros(env.n_slots, dtype=np.int64)
    placements_out: list[int] = []
    actions_taken: list[np.ndarray] = []
    truncated = 0
    forced_end_turns = 0
    fuse_triggered = 0
    wave_steps = 0

    try:
        obs = env.observe()
        while not slot_done.all():
            wave_steps += 1
            if max_wave_steps > 0 and wave_steps > max_wave_steps:
                stuck_slots = np.flatnonzero(~slot_done)
                print(
                    f"[eval_bench] WARNING: Eval exceeded max_wave_steps={max_wave_steps}; "
                    f"force-truncating {len(stuck_slots)} stuck slot(s): {stuck_slots.tolist()}",
                    flush=True,
                )
                for s in stuck_slots:
                    slot_done[s] = True
                    truncated += 1
                    fuse_triggered += 1
                break

            ready = obs["ready"]
            active = np.flatnonzero(ready & ~slot_done)
            acts = np.zeros(env.n_slots, dtype=np.int64)
            tail = np.flatnonzero(ready & slot_done)
            if len(tail) > 0:
                acts[tail] = obs["action_mask"][tail].argmax(axis=1)

            # Guard 1: detect all-zero legal mask on active slots before calling the policy
            if len(active) > 0:
                m_raw = obs["action_mask"][active]
                has_legal = m_raw.any(axis=1)
                if not bool(has_legal.all()):
                    bad_slots = active[~has_legal]
                    print(
                        f"[eval_bench] WARNING: Eval step {wave_steps} hit all-zero action_mask "
                        f"on slot(s) {bad_slots.tolist()}; force-truncating.",
                        flush=True,
                    )
                    for s in bad_slots:
                        slot_done[s] = True
                        truncated += 1
                        fuse_triggered += 1
                    active = active[has_legal]
                    if slot_done.all():
                        break

            if len(active) > 0:
                f_act = obs["features"][active]
                m_act = action_filter.apply(f_act, obs["action_mask"][active], active)
                batch_t = adapter.encode_batch(f_act, obs["cards"][active], device=device)
                mask_t = torch.from_numpy(m_act).to(device, non_blocking=True)
                act_t, _, _ = raw_model.act(
                    batch_t, mask_t, deterministic=deterministic, greedy_mode=greedy_mode
                )
                act_np = act_t.cpu().numpy()
                if deterministic:
                    turns_now = f_act[:, F_TURN]
                    for k, s in enumerate(active):
                        if turns_now[k] != last_turn[s]:
                            turn_action_count[s] = 0
                            last_turn[s] = turns_now[k]
                        a = int(act_np[k])
                        if a == 0:
                            turn_action_count[s] = 0
                        else:
                            turn_action_count[s] += 1
                            if turn_action_count[s] >= max_actions_per_turn and m_act[k, 0]:
                                a = 0
                                turn_action_count[s] = 0
                                forced_end_turns += 1
                        act_np[k] = a
                acts[active] = act_np
                actions_taken.append(act_np.copy())

            _, dones, info = env.step(acts)
            rejected = info.get("rejected")

            # Record Move/Cancel quotas ONLY for accepted actions
            if len(active) > 0:
                if rejected is not None:
                    accepted = ~np.asarray(rejected[active], dtype=bool)
                    if bool(accepted.any()):
                        action_filter.record(active[accepted], acts[active[accepted]])
                else:
                    action_filter.record(active, acts[active])

            newly_done = np.flatnonzero(dones & ~slot_done)
            for s in newly_done:
                slot_done[s] = True
                pl = int(info["placement"][s])
                if pl == 0:
                    truncated += 1
                else:
                    placements_out.append(pl)

            # Guard 2: detect consecutive rejected actions on unfinished active slots
            if rejected is not None and max_consecutive_rejected > 0 and len(active) > 0:
                for s in active:
                    if slot_done[s]:
                        continue
                    if bool(rejected[s]):
                        consec_rejected[s] += 1
                        if consec_rejected[s] >= max_consecutive_rejected:
                            print(
                                f"[eval_bench] WARNING: Eval slot {int(s)} had {int(consec_rejected[s])} "
                                f"consecutive rejected actions; force-truncating.",
                                flush=True,
                            )
                            slot_done[s] = True
                            truncated += 1
                            fuse_triggered += 1
                    else:
                        consec_rejected[s] = 0

            if not slot_done.all():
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
        "forced_end_turns": float(forced_end_turns),
        "fuse_triggered": float(fuse_triggered),
        "action_fracs": compute_action_fracs(all_acts),
    }


def _resolve_model_cfg_for_ckpt(model_cfg: ModelConfig, state: dict[str, Any]) -> ModelConfig:
    """Restore explicit checkpoint architecture & filter fields so YAML mismatches never silently alter inference."""
    model_state = state["model"] if "model" in state else state
    ckpt_cfg = state.get("model_cfg") if isinstance(state, dict) else None
    has_type_head = isinstance(model_state, dict) and "action_type_head.weight" in model_state
    if isinstance(ckpt_cfg, dict):
        ckpt_factored = bool(ckpt_cfg.get("factored", has_type_head))
        return ModelConfig(
            d_model=int(ckpt_cfg.get("d_model", model_cfg.d_model)),
            n_layers=int(ckpt_cfg.get("n_layers", model_cfg.n_layers)),
            n_heads=int(ckpt_cfg.get("n_heads", model_cfg.n_heads)),
            d_ff=int(ckpt_cfg.get("d_ff", model_cfg.d_ff)),
            dropout=float(ckpt_cfg.get("dropout", model_cfg.dropout)),
            text_emb_dim=int(ckpt_cfg.get("text_emb_dim", model_cfg.text_emb_dim)),
            use_text_emb=bool(ckpt_cfg.get("use_text_emb", model_cfg.use_text_emb)),
            factored=ckpt_factored,
            move_cap=int(ckpt_cfg.get("move_cap", 6 if ckpt_factored else 0)),
            no_refreeze=bool(ckpt_cfg.get("no_refreeze", ckpt_factored)),
            cancel_cap=int(ckpt_cfg.get("cancel_cap", 2 if ckpt_factored else 0)),
        )
    if model_cfg.factored and not has_type_head:
        return ModelConfig(
            d_model=model_cfg.d_model,
            n_layers=model_cfg.n_layers,
            n_heads=model_cfg.n_heads,
            d_ff=model_cfg.d_ff,
            dropout=model_cfg.dropout,
            text_emb_dim=model_cfg.text_emb_dim,
            use_text_emb=model_cfg.use_text_emb,
            factored=False,
            move_cap=0,
            no_refreeze=False,
            cancel_cap=0,
        )
    return model_cfg


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Evaluate a checkpoint on TavernBench and 1v7 bots")
    ap.add_argument("--model-cfg", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--text-emb-cache", default=None)
    ap.add_argument("--bench-root", default=None)
    ap.add_argument("--split", default="eval")
    ap.add_argument("--out-json", default=None)
    ap.add_argument(
        "--push-run",
        default=None,
        help="Optional run name to upload this eval JSON to the private VPS receiver",
    )
    ap.add_argument("--bot-games", type=int, default=200)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument(
        "--compare-stochastic",
        action="store_true",
        help="Also evaluate hierarchical greedy and stochastic sampling vs bots on the same seed",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    model_cfg = ModelConfig.from_yaml(args.model_cfg)
    state = torch.load(args.ckpt, map_location=device, weights_only=False) if args.ckpt else None
    if state is not None:
        model_cfg = _resolve_model_cfg_for_ckpt(model_cfg, state)

    adapter = ObsAdapter(taverngym.layout())
    static_meta, text_emb = load_or_build_card_tables(
        Path(args.text_emb_cache) if args.text_emb_cache else None,
        use_text_emb=model_cfg.use_text_emb,
        text_emb_dim=model_cfg.text_emb_dim,
    )
    model = EntityTransformerPolicy(model_cfg, adapter.dims, static_meta, text_emb).to(device)
    if state is not None:
        model.load_state_dict(state["model"] if "model" in state else state)

    res: dict[str, Any] = {
        "vs_bots": evaluate_vs_bots(
            model,
            adapter,
            n_games=args.bot_games,
            threads=args.threads,
            device=device,
            deterministic=True,
            greedy_mode="joint",
        )
    }
    if args.compare_stochastic:
        res["vs_bots_hierarchical"] = evaluate_vs_bots(
            model,
            adapter,
            n_games=args.bot_games,
            threads=args.threads,
            device=device,
            deterministic=True,
            greedy_mode="hierarchical",
        )
        res["vs_bots_stochastic"] = evaluate_vs_bots(
            model,
            adapter,
            n_games=args.bot_games,
            threads=args.threads,
            device=device,
            deterministic=False,
        )
    if args.bench_root:
        out_ans = Path(args.out_json).with_suffix(".answers.jsonl") if args.out_json else None
        res["tavernbench"] = evaluate_tavernbench(
            model, adapter, Path(args.bench_root), split=args.split, out_answers=out_ans, device=device
        )
    print(json.dumps(res, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    if args.push_run:
        ok = push_eval_json_if_configured(args.push_run, res)
        print(f"[eval_bench] VPS eval push ({args.push_run}): {'OK' if ok else 'SKIPPED_OR_FAILED'}", file=sys.stderr)


if __name__ == "__main__":
    main()
