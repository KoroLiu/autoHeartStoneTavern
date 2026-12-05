# Experiment Log & Post-Mortem Ledger

Structured record of all training runs, verified benchmarks, root-cause failures, and architectural lessons learned on `autoHeartStoneTavern` (`TavernGym` 37.0.2, `2 × RTX 4090 48 GB`, pure FP32 unless noted).

Raw per-iteration telemetry (`metrics.jsonl`) and 200-game + 288-task `TavernBench` evaluation outputs live under `results/<run_name>/`.

---

## 1. Run Summary Ledger

| Run | Model / Head | Mode & Key Hyperparams | Iters / Decisions / Time | Train Place (Top4) | 200g 1v7 Joint Greedy (Top1 / Top4) | 200g 1v7 Hier / Stoch | Full 288-Task TavernBench (Dec / Full) | Key Actions (`Move / Play / Buy / Refr / Upg / Sell`) | Outcome & Takeaway |
|---|---|---|---|---:|---:|---:|---:|---|---|
| `rung1_small_v1` | `small` (~3M), flat 245 | `bots` (1v7), no `turn_action_caps`, `ent=0.01` | 101 iters / ~2h24m | 5.09 (37.5%) | — | — | — | `dec/g = 15,200` | **Failed (action-loop exploit)**. Zero-cost `Move/Freeze` loops ran uncapped. Fixed via `turn_action_caps` + watchdog. |
| `rung1_small_v2` | `small` (~3M), flat 245 | `bots` (1v7), `turn_action_caps=[15..60]`, `ent=0.01` -> `0.002` at iter 500 | 895 iters / ~119M dec / 4h48m | 2.72 (86.3%) | **6.125** at it500 (19.5% Top4); **6.875** at it800 | stoch 3.00 (it500) | 37.5% / 52.1% (it500); 30-task 26.1% (it800) | `Move=82.9%`, `Buy=0.86%`, `dec/g=640` | **Failed (flat-head Move domination + greedy swap loop)**. Lowering `ent_coef` alone did not cure flat 42-Move multiplicity bias. Also hit NCCL timeout at it511 -> added rollout fuses (PR #4). |
| `small_factored_v1` | `small` (~3M), **Factored 14-type** + `ActionFilter` | `mixed` (4v4), `ent=0.002`, `lr=3e-4`, `use_text_emb=false` | 200 iters / 9.9M dec / **22m16s** | 3.24 (77.3%) | **2.500** (26.0% / 89.5%, 0 forced EndTurn) | 2.585 / 2.770 | **37.4% / 52.0%** (graded 54.3% / 64.8%) | `22.8 / 14.1 / 5.4 / 9.1 / 1.29 / 0.00%` (greedy) | **Breakthrough**. 45× fewer decisions than `v2`, greedy jumped `6.875 -> 2.500` and beat stochastic (`2.770`). Exposed `sell=0.0%` against weak bots. |
| `paper18m_stage1` | `paper` (~18M), **Factored 14-type** + `ActionFilter` | `mixed` (4v4), `ent=0.002`, `lr=1.5e-4`, `use_text_emb=true` (**fell back to zeros: no `sentence_transformers` on GPU node**) | 600 iters / 80.4M dec / 4h20m | 2.70 (90.2%, Top1 23.6%) | **1.775** (**50.5% / 96.5%**, 2 forced EndTurns) | 1.825 / **1.675** (Top1 59.0%) | **32.5% / 48.3%** (graded 49.6% / 61.2%) | `9.8 / 22.3 / 8.5 / 18.5 / 0.70 / 0.03%` (greedy) | **Bot ceiling maxed + bot-farming overfit exposed**. Crushed bots (`1.775`, 96.5% Top4) with `Move=6.8%`, but over-training 400 extra iters on weak bots halved `Upgrade` (`1.29% -> 0.70%`), doubled `Refresh` (`18.5%`), dropped `norm_ent` to `0.178`, and degraded `TavernBench` (`37.4% -> 32.5%`). |

---

## 2. Granular Trajectory Highlights (`paper18m_stage1`, `results/paper18m_stage1/metrics.jsonl`)

| Iter | 4v4 Place | 4v4 Top4 | 1v7 Joint Greedy | 1v7 Hier Greedy | TB30 Dec% | `norm_ent` | `type_ent` | `target_ent` | `EV` | `dec/g` | `Move%` | `Refr%` | `Upg%` | `Sell%` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | 5.014 | 38.5% | 4.062 | 4.359 | 26.1% | 0.597 | 0.93 | 0.81 | 0.353 | 144 | 9.8% | 7.3% | 2.43% | 0.48% |
| 50 | 4.270 | 54.1% | 3.406 | 3.406 | 26.1% | 0.474 | 0.76 | 0.68 | 0.486 | 180 | 8.3% | 10.7% | 2.26% | 0.28% |
| 100 | 3.180 | 78.1% | **2.000** | 2.094 | **39.1%** | 0.368 | 0.65 | 0.54 | 0.544 | 248 | 5.4% | 14.3% | 1.72% | 0.04% |
| 200 | 2.877 | 85.2% | 1.891 | 1.844 | 13.0% | 0.271 | 0.49 | 0.36 | 0.594 | 289 | 1.4% | 12.2% | 1.33% | 0.07% |
| 400 | 2.834 | 87.1% | **1.609** | 1.734 | 17.4% | 0.204 | 0.41 | 0.29 | 0.588 | 273 | 2.5% | 11.9% | 1.32% | 0.03% |
| 500 | 2.801 | 87.7% | 1.703 | **1.609** | 21.7% | 0.173 | 0.34 | 0.26 | 0.607 | 303 | 2.6% | 15.2% | 1.11% | 0.21% |
| 600 | 2.703 | 90.2% | 1.656 | 1.641 | 21.7% | 0.178 | 0.32 | 0.30 | 0.598 | 308 | 6.8% | 14.5% | 1.20% | 0.53% |

### Per-Scenario `TavernBench` Regression (`small_factored_v1` it200 -> `paper18m_stage1` it600)
- **Combat (`B1..B6, R2`)**: `100%` -> `100%` (simulator preview).
- **Improved**: `D1` hero select (`37.5% -> 50.0%`), `D3` (`12.5% -> 25.0%`), `O3` (`75.0% -> 87.5%`), `P1` (`12.5% -> 25.0%`), `T1/T2/T3` (`12.5%/12.5%/25.0% -> 25.0%/37.5%/37.5%`).
- **Degraded (bot-farming overfit signature)**: `N1` (`37.9% -> 17.2%`), `N2` (`40.7% -> 18.5%`), `O1` (`62.5% -> 25.0%`), `O4` (`37.5% -> 12.5%`), `O5` (`62.5% -> 25.0%`), `E3` (`0.0% -> 0.0%`).

---

## 3. Hard-Won Engineering & RL Lessons (Do Not Repeat)

1. **Flat 245-Action Head Gets Swamped by 42 `Move` Slots (PR #6)**:
   - On a 7-minion board, `taverngym` has `7 × 6 = 42` legal `Move` actions vs 1 `EndTurn` / 1 `Upgrade`. Always keep `factored: true` (14 action-type groups) + `ActionFilter` (`move_cap=6`, `no_refreeze=True`, `cancel_cap=2`, recorded strictly AFTER `env.step()` on non-rejected actions).
2. **Never Trim PPO Batches by Completion-Order Prefix (PR #6, caught by Codex Red-Team)**:
   - `episode_buffer.py` appends episodes as slots finish -> 8th/7th place losers sit at the front, 1st/2nd place winners sit at the tail. `ppo_update_step` MUST subsample uniformly (`keep_idx` seeded with `iteration`) before cross-rank/minibatch alignment.
3. **Always Put Rollout Fuses in BOTH Training AND Rank-0 Eval (PR #4 & PR #6)**:
   - Rank 0 evaluates while ranks 1..N block at `dist.barrier()`. Both `episode_buffer.py` and `eval_bench.py` now enforce all-zero mask, consecutive-rejected, and `max_wave_steps` fuses.
4. **Never Grind Scripted Bots Past `eval_1v7 <= 2.0` / `4v4 top4 >= 80%`**:
   - `paper18m_stage1` hit `eval_1v7 = 2.000` and peak `TB30 = 39.1%` at `iter 100` (32 min). Running to `iter 600` against weak bots taught low-tier tempo cheese (`Upgrade` halved to `0.70%`, `Refresh` doubled to `18.5%`, `Sell = 0.03%`) and hurt `TavernBench`.
5. **Preserve Best-`TavernBench` Checkpoints**:
   - `keep_full_checkpoints: 2` overwrote `iter 100..550`! Stage 2 should add best-`TavernBench` / best-eval checkpoint pinning (and periodic slim policy-only snapshots for the opponent pool).
6. **Card Rule-Text Embeddings (`sentence_transformers`) on GPU Node**:
   - `paper18m_stage1` trained with `text_emb = 0` because `sentence_transformers` was not installed in the GPU node's Conda env. Before enabling non-zero `card_text_emb.npy` when resuming from `paper18m_stage1` weights, **zero-initialize `card_enc.text_proj.weight`** (otherwise random `text_proj` weights multiplied by sudden non-zero BGE vectors will shock the policy!).
7. **Checkpoint Loading Compatibility**:
   - `_resolve_model_cfg_for_ckpt` restores all saved architecture & filter fields (including `n_heads`, `factored`, caps) so legacy flat checkpoints (`configs/model_small_flat.yaml`) never silently misload.
8. **Granular Data Sync (Plan B2, PR #8)**:
   - Never ask for manual tarballs or SSH tunnels into shared campus servers. Training pushes gzipped `metrics.jsonl` and `--push-run` pushes `eval.json` to the private VPS; pull locally anytime via `python scripts/pull_vps_data.py --all`.

---

## 4. Immediate Stage 2 Priorities (Handoff Checklist)

1. **`diagnose_play.py` (Turn-by-Turn Behavior Diagnostics)**:
   - Measure Turn 1–12: `avg_tier`, `board_size`, `unspent_gold`, `buy/sell/refresh/upgrade` counts, and `warband_stats` (`Attack + Health`). Compare against human MMR benchmarks to prove whether Stage 2 breaks the low-tier tempo ceiling.
2. **Stage 2/3 Opponent Upgrades (`opponent_pool.py` + optional `library.py`)**:
   - **PFSP Historical Snapshot Pool**: `4 learners + 4 historical snapshots` -> `8-seat PFSP self-play`, weighted toward opponents with lower learner win-rate.
   - **Paper-Faithful Calibrated Strength Library (Appendix C, high leverage for late-game scaling)**: Evaluate adding turn-indexed opponent boards scaled to progressive target strength curves (e.g., Firestone public `warbandStats` brackets, personal non-commercial local cache only, never committed to git) so staying Tier 2 on Turn 8–10 gets punished cleanly.
3. **Cross-Stage `--init-from` + Paper Table 7 `KL Anchor`**:
   - Load weights only (reset optimizer & iter counter) + `anchor_coef = 0.1` for first 100 iters against frozen stage-start logits; pin best-`TavernBench` checkpoint and save lightweight policy snapshots for the league pool.
4. **Optional Text Embedding Activation**:
   - Install `sentence-transformers` (or transfer cached `card_text_emb.npy` `< 5 MB`) and handle `text_proj` zero-init cleanly on `--init-from` if transitioning from zero-text Stage 1 weights.
