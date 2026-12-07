"""One-shot S3-M0 verification script for `PrentendYan/taverngym-37.2` (local & node01)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import taverngym
import torch

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from autotavern_rl.action_filter import ActionFilter  # noqa: E402
from autotavern_rl.card_text_emb import load_or_build_card_tables  # noqa: E402
from autotavern_rl.env_runner import (  # noqa: E402
    DEFAULT_PATCH_37_2_PRESET,
    EnvRunner,
    build_env_config,
    taverngym_capabilities,
)
from autotavern_rl.model import EntityTransformerPolicy, ModelConfig  # noqa: E402
from autotavern_rl.obs_adapter import ObsAdapter  # noqa: E402
from autotavern_rl.rust_library import build_rust_library_spec, extract_lib_entry_from_player  # noqa: E402

_F_PENDING_TIMEWARP = 67


def run_verification(n_games: int = 8, steps: int = 300, threads: int = 4) -> dict:
    t0 = time.perf_counter()
    caps = taverngym_capabilities()
    if not caps["supports_preset_37_2"]:
        raise RuntimeError(f"Installed taverngym does not support preset='37.2': {caps}")
    if not caps["has_observe_into"] or not caps["has_library_spec"]:
        raise RuntimeError(f"Installed taverngym lacks observe_into or LibrarySpec: {caps}")

    catalog = json.loads(taverngym.catalog_json())
    assert len(catalog) + 1 == caps["n_cards"], "N_CARDS mismatch with catalog_json"
    texts = " ".join((c.get("text") or "") for c in catalog)
    has_resilient = "Resilient" in texts
    has_mission = "Mission:" in texts
    if not (has_resilient and has_mission):
        raise RuntimeError(f"Missing 37.2 mechanics in catalog: resilient={has_resilient}, mission={has_mission}")

    # 1) 37.2 preset rollout + observe_into bit-parity + ObsAdapter/ActionFilter/Model forward
    runner = EnvRunner(n_games=n_games, seed=42, threads=threads, controlled=(0,), preset=DEFAULT_PATCH_37_2_PRESET)
    env = runner.make_wave_env()
    o_copy = env.observe()
    o_into = env.observe_into()
    observe_into_exact = bool(
        np.array_equal(o_copy["features"], o_into["features"])
        and np.array_equal(o_copy["cards"], o_into["cards"])
        and np.array_equal(o_copy["action_mask"], o_into["action_mask"])
        and np.array_equal(o_copy["ready"], o_into["ready"])
    )
    if not observe_into_exact:
        raise RuntimeError("observe_into() output differs from observe()")

    adapter = ObsAdapter(taverngym.layout())
    static_meta, text_emb = load_or_build_card_tables(None, use_text_emb=False)
    policy = EntityTransformerPolicy(
        ModelConfig(d_model=64, n_layers=2, n_heads=4, d_ff=128, dropout=0.0, use_text_emb=False, factored=True),
        adapter.dims,
        static_meta,
        text_emb,
    )
    af = ActionFilter(n_slots=n_games, move_cap=6, no_refreeze=True, cancel_cap=2)
    all_idx = np.arange(n_games, dtype=np.int64)

    timewarp_steps = 0
    finished_games = 0
    captured: dict[int, list[dict]] = {}
    for step_i in range(steps):
        o = env.observe_into(o_into)
        timewarp_steps += int((o["features"][:, _F_PENDING_TIMEWARP] > 0.5).sum())
        ready_idx = all_idx[o["ready"]]
        if step_i < 20:
            acts = np.zeros(n_games, dtype=np.int64)
            if ready_idx.size > 0:
                filtered = af.apply(o["features"][ready_idx], o["action_mask"][ready_idx], ready_idx)
                batch = adapter.encode_batch(o["features"][ready_idx], o["cards"][ready_idx])
                with torch.no_grad():
                    acts_t, logp, val = policy.act(batch, torch.from_numpy(filtered), deterministic=False)
                if not (torch.isfinite(logp).all() and torch.isfinite(val).all()):
                    raise RuntimeError("Non-finite policy outputs under 37.2")
                acts[ready_idx] = acts_t.numpy()
        else:
            acts = np.array([int(np.flatnonzero(m)[0]) if m.any() else 0 for m in o["action_mask"]], dtype=np.int64)
        _, dones, info = env.step(acts)
        if info["rejected"].any():
            raise RuntimeError(f"Rejected action during 37.2 rollout at step {step_i}")
        if step_i < 20 and ready_idx.size > 0:
            accepted_idx = ready_idx[~info["rejected"][ready_idx]]
            if accepted_idx.size > 0:
                af.record(accepted_idx, acts[accepted_idx])
        finished_games += int(dones.sum())

        if len(captured) < 5:
            state = json.loads(env.save(0))
            g = state["game"]
            t = int(g["turn"])
            if g.get("phase") == "Recruit" and t >= 1 and len(captured.get(t, [])) < 2:
                for p in g["players"]:
                    if p.get("alive") and p.get("board"):
                        captured.setdefault(t, []).append(extract_lib_entry_from_player(p, include_extras=True))
                        break

    if timewarp_steps <= 0:
        raise RuntimeError("No Timewarp visits observed during 37.2 rollout")

    # 2) Rust-native LibrarySpec end-to-end + thread invariance
    first_round = min(captured)
    captured[first_round][0]["buffs"] = [["undead", 4, 2], ["spell", 2, 1]]
    spec = build_rust_library_spec(
        seats=[1, 2, 3, 4],
        entries_by_round=captured,
        run_seed=2026372,
        extras=True,
    )
    cfg = build_env_config(preset=DEFAULT_PATCH_37_2_PRESET)

    def _run_lib(th: int) -> tuple[list[str], int, dict]:
        lenv = taverngym.BatchEnv(n_games=4, seed=700, controlled=(0,), config=cfg, threads=th, library=spec)
        lbuf = None
        for _ in range(150):
            lbuf = lenv.observe_into(lbuf)
            lacts = [int(np.flatnonzero(m)[0]) if m.any() else 0 for m in lbuf["action_mask"]]
            _, _, linfo = lenv.step(lacts)
            if linfo["rejected"].any():
                raise RuntimeError("Rejected action under Rust LibrarySpec")
        return [lenv.save(i) for i in range(4)], int(lenv.lib_errors()), dict(lenv.lib_info())

    s1, err1, info1 = _run_lib(1)
    s4, err4, _ = _run_lib(min(4, threads))
    if err1 != 0 or err4 != 0:
        raise RuntimeError(f"Non-zero lib_errors: threads=1 -> {err1}, threads=4 -> {err4}")
    if s1 != s4:
        raise RuntimeError("Rust LibrarySpec saves differ across thread counts")

    return {
        "status": "PASS",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "capabilities": caps,
        "has_resilient": has_resilient,
        "has_mission": has_mission,
        "observe_into_exact": observe_into_exact,
        "timewarp_steps_seen": timewarp_steps,
        "finished_games": finished_games,
        "library_rounds_captured": sorted(captured.keys()),
        "lib_errors": err1,
        "lib_info": info1,
        "library_thread_invariant": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify PrentendYan/taverngym-37.2 integration (S3-M0)")
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    report = run_verification(n_games=args.games, steps=args.steps, threads=args.threads)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
