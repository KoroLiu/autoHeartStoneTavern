# Experiment Log (Raw Facts & Open Questions)

Structured record of all training runs, verified benchmarks, and confirmed engineering fixes on `autoHeartStoneTavern` (`TavernGym` 37.0.2, `2 × RTX 4090 48 GB`, pure FP32 unless noted).

> **Scientific Discipline Note**: Sections 1–3 record **verified facts and raw measurements only**. Section 4 lists **unverified hypotheses and open questions** — do NOT treat them as proven root causes. Before designing Stage 2, feed the raw `results/` files + core code directly to an independent GPT/Codex session (without anchoring it on Section 4) for unguided RL dynamics and mechanism diagnosis.

Raw per-iteration telemetry (`metrics.jsonl`) and 200-game + 288-task `TavernBench` evaluation outputs live under `results/<run_name>/`.

---

## 1. Verified Run Summary Ledger (Raw Observations)

| Run | Model / Head | Mode & Key Hyperparams | Iters / Decisions / Time | Train Place (Top4) | 200g 1v7 Joint Greedy (Top1 / Top4) | 200g 1v7 Hier / Stoch | Full 288-Task TavernBench (Dec / Full) | Greedy Action Fracs (`Move / Play / Buy / Refr / Upg / Sell`) | Verified Runtime Notes |
|---|---|---|---|---:|---:|---:|---:|---|---|
| `rung1_small_v1` | `small` (~3M), flat 245 | `bots` (1v7), no `turn_action_caps`, `ent=0.01` | 101 iters / ~2h24m | 5.09 (37.5%) | — | — | — | `dec/g = 15,200` | Uncapped zero-cost `Move/Freeze` loops; halted manually. |
| `rung1_small_v2` | `small` (~3M), flat 245 | `bots` (1v7), `turn_action_caps=[15..60]`, `ent=0.01` -> `0.002` at it500 | 895 iters / ~119M dec / 4h48m | 2.72 (86.3%) | 6.125 at it500 (19.5% Top4); 6.875 at it800 | stoch 3.00 (it500) | 37.5% / 52.1% (it500); 30-task 26.1% (it800) | `Move=82.9%`, `Buy=0.86%`, `dec/g=640` (train) | Flat head stayed Move-dominated even after `ent=0.002`; NCCL timeout at it511 -> rollout fuses added (PR #4). |
| `small_factored_v1` | `small` (~3M), Factored 14-type + `ActionFilter` | `mixed` (4v4), `ent=0.002`, `lr=3e-4`, `use_text_emb=false` | 200 iters / 9.9M dec / 22m16s | 3.24 (77.3%) | **2.500** (26.0% / 89.5%, 0 forced EndTurn) | 2.585 / 2.770 | **37.4% / 52.0%** (graded 54.3% / 64.8%) | `22.8 / 14.1 / 5.4 / 9.1 / 1.29 / 0.00%` | 0 truncations, 0 fuses; `results/small_factored_v1/`. |
| `paper18m_stage1` | `paper` (~18M), Factored 14-type + `ActionFilter` | `mixed` (4v4), `ent=0.002`, `lr=1.5e-4`, `use_text_emb=true` (**runtime warning: `No module named 'sentence_transformers'` -> all-zero `text_emb`**) | 600 iters / 80.4M dec / 4h20m | 2.70 (90.2%, Top1 23.6%) | **1.775** (**50.5% / 96.5%**, 2 forced EndTurns) | 1.825 / **1.675** (Top1 59.0%) | **32.5% / 48.3%** (graded 49.6% / 61.2%) | `9.8 / 22.3 / 8.5 / 18.5 / 0.70 / 0.03%` | 0 truncations, 0 fuses; `results/paper18m_stage1/`. |

---

## 2. Granular Trajectory Snapshot (`results/paper18m_stage1/metrics.jsonl`)

| Iter | 4v4 Place | 4v4 Top4 | 1v7 Joint Greedy | 1v7 Hier Greedy | TB30 Dec% | `norm_ent` | `type_ent` | `target_ent` | `EV` | `dec/g` | `Move%` | `Refr%` | `Upg%` | `Sell%` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | 5.014 | 38.5% | 4.062 | 4.359 | 26.1% | 0.597 | 0.93 | 0.81 | 0.353 | 144 | 9.8% | 7.3% | 2.43% | 0.48% |
| 50 | 4.270 | 54.1% | 3.406 | 3.406 | 26.1% | 0.474 | 0.76 | 0.68 | 0.486 | 180 | 8.3% | 10.7% | 2.26% | 0.28% |
| 100 | 3.180 | 78.1% | 2.000 | 2.094 | 39.1% | 0.368 | 0.65 | 0.54 | 0.544 | 248 | 5.4% | 14.3% | 1.72% | 0.04% |
| 200 | 2.877 | 85.2% | 1.891 | 1.844 | 13.0% | 0.271 | 0.49 | 0.36 | 0.594 | 289 | 1.4% | 12.2% | 1.33% | 0.07% |
| 400 | 2.834 | 87.1% | 1.609 | 1.734 | 17.4% | 0.204 | 0.41 | 0.29 | 0.588 | 273 | 2.5% | 11.9% | 1.32% | 0.03% |
| 500 | 2.801 | 87.7% | 1.703 | 1.609 | 21.7% | 0.173 | 0.34 | 0.26 | 0.607 | 303 | 2.6% | 15.2% | 1.11% | 0.21% |
| 600 | 2.703 | 90.2% | 1.656 | 1.641 | 21.7% | 0.178 | 0.32 | 0.30 | 0.598 | 308 | 6.8% | 14.5% | 1.20% | 0.53% |

### Per-Scenario 288-Task `TavernBench` Diff (`small_factored_v1` it200 -> `paper18m_stage1` it600)
- **Combat (`B1..B6, R2`)**: `100%` -> `100%` (simulator preview).
- **Higher in `paper18m_stage1`**: `D1` (`37.5% -> 50.0%`), `D3` (`12.5% -> 25.0%`), `O3` (`75.0% -> 87.5%`), `P1` (`12.5% -> 25.0%`), `T1/T2/T3` (`12.5%/12.5%/25.0% -> 25.0%/37.5%/37.5%`).
- **Lower in `paper18m_stage1`**: `N1` (`37.9% -> 17.2%`), `N2` (`40.7% -> 18.5%`), `O1` (`62.5% -> 25.0%`), `O4` (`37.5% -> 12.5%`), `O5` (`62.5% -> 25.0%`), `D4/D5` (`56.3%/50.0% -> 37.5%/37.5%`), `T4` (`75.0% -> 50.0%`). `E3` stayed `0.0%`.

---

## 3. Confirmed Engineering Bugs Fixed (Verified by Tests & Runs)

1. **Flat 245-Action Head Multiplicity Bias (Fixed in PR #6)**: On a 7-minion board, 42 legal `Move` actions swamp single-slot actions (`EndTurn`/`Upgrade`). Fixed with 14-group Factored Action Head + `ActionFilter` (`move_cap=6, no_refreeze=True, cancel_cap=2`, `record()` called strictly after `env.step()` on accepted actions).
2. **Completion-Order Prefix Trimming Dropped Winners (Fixed in PR #6, caught by Codex)**: `episode_buffer.py` appends episodes by finish order (8th first, 1st last); prefix slicing dropped late-finishing winners. Fixed with iteration-seeded uniform random subsampling (`keep_idx`).
3. **Rank-0 Eval Missing Rollout Fuses (Fixed in PR #6, caught by Codex)**: Added all-zero mask, consecutive-rejected, and `max_wave_steps` fuses to `eval_bench.py`.
4. **Missing `sentence_transformers` on GPU Node (Verified Runtime Warning)**: `paper18m_stage1` ran with zero `text_emb`. If enabling real BGE text embeddings on `--init-from`, handle `card_enc.text_proj.weight` initialization carefully (e.g., zero-init so random weights don't shock loaded policy).
5. **Plan B2 Granular VPS Sync (PR #8)**: Training auto-uploads gzipped `metrics.jsonl`; `eval_bench --push-run` uploads `eval.json`; pull locally via `python scripts/pull_vps_data.py --all`.

---

## 4. Unverified Hypotheses & Open Questions (HAND OFF TO GPT / CODEX FIRST!)

> **IMPORTANT FOR NEXT AGENT (Claude Code)**: The items below are **preliminary, unverified observations — NOT settled conclusions**. Before designing Stage 2 mechanisms, hand the raw files (`results/small_factored_v1/{metrics.jsonl,eval.json}`, `results/paper18m_stage1/{metrics.jsonl,eval.json}`, `model.py`, `ppo_train.py`, `eval_bench.py`) directly to **Codex (GPT)** for an independent RL dynamics & mechanism root-cause audit!

Open mechanistic questions for Codex (GPT) to investigate from the raw data & code:
1. **Why did 1v7 greedy improve (`2.500 -> 1.775`, `Top1 50.5%`, `Top4 96.5%`) while full 288-task `TavernBench` decision accuracy dropped (`37.4% -> 32.5%`, especially `N1/N2/O1/O4/O5`)?**
   - Candidate hypotheses to test (not proven): (a) overfitting to weak scripted bots via low-tier tempo / high-refresh play (`Upgrade 1.29% -> 0.70%`, `Refresh 9.1% -> 18.5%`, `Sell 0.03%`); (b) value-head calibration / saturation on out-of-distribution high-MMR `TavernBench` states (since `D1/D3/D5/E3/O1..O5/P1..P5/T1..T5` are evaluated via `value(s)`!); (c) entropy over-sharpening (`norm_ent -> 0.178`) or joint vs type-only entropy gradient distortion; (d) `gamma=1.0, gae_lambda=0.995` credit assignment decay over `~308 dec/g`; (e) missing rule-text embeddings (`text_emb = 0`).
2. **Why did `paper18m_stage1` stochastic (`1.675`, `Top1 59.0%`) beat both joint greedy (`1.775`) and hierarchical greedy (`1.825`), whereas `small_factored_v1` greedy (`2.500`) beat stochastic (`2.770`)?**
3. **What is the highest-leverage Stage 2 mechanism upgrade** (e.g., `diagnose_play.py` turn-by-turn board/tier/gold audit first, PFSP historical opponent pool vs paper Appendix C calibrated strength-curve library, cross-stage `KL Anchor`, best-`TavernBench` checkpoint pinning, entropy/GAE/value-head adjustments)?
