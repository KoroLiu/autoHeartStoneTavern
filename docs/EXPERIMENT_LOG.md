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

---

## 5. Stage 2A Verified Baselines & 2-GPU Profiling (`results/stage2a_baselines/`, 2026-12-05)

All measurements below were run on `TavernGym 37.0.2.256589`, `SEEDSET_ACCEPT = 30_000`, reusing the frozen node01 `R1-v0` library (`2,000` bot games, `curve_source = sim_bot_relative`, T1–T4 ratios `1.0 / 1.5 / 2.25 / 3.375`) and `HELD_OUT` R3 reference pool (`S-200`, `L-575`, `rung1_v2-875`). Small summary JSONs live in `results/stage2a_baselines/` (59 files, 855 KiB); per-game/per-item/per-table logs and Chrome traces are archived on VPS and `<LOCAL_DATA_ROOT>/runs/`.

### Integrity & Parity Verification
- **R2 `network` exact parity vs Stage 1 archive**: `S-200` `0.373879032706` (`diff = 0.00e+00`), `L-600` `0.325330390360` (`diff = 0.00e+00`).
- **Zero runtime anomalies**: `truncated = 0`, `inject_fail = 0` across all 20,480 R1 games and 256 R3 tables; `fallback_count = 0` across all 4 models × 2 R2 modes.
- **R1-v0 scale quality (`frac_in_0.5_2`, L-600 sample)**: T1 `100.0%` (`n=42,499`), T2 `100.0%` (`n=42,935`), T3 `99.89%` (`n=40,499`), T4 `93.44%` (`n=33,994`) — all well above the 80% threshold.

### 5.1 R1-v0 Tiered Exam (`n = 512` games/tier, `SEEDSET_ACCEPT = 30_000`)

**Primary decoding (`sample`, avg placement with 95% bootstrap CI; Top1% / Top4%)**:

| Tier | `S-200` | `L-575` | `L-600` | `rung1_v2-875` (flat) |
|---|---|---|---|---|
| T0 (bots) | `2.748 [2.615, 2.889]` (24.2 / 86.5) | `1.676 [1.584, 1.771]` (59.4 / 97.1) | **`1.588 [1.510, 1.674]`** (59.8 / 98.2) | `2.744 [2.607, 2.887]` (28.7 / 85.7) |
| T1 (×1.0) | `2.373 [2.215, 2.535]` (48.2 / 84.4) | `1.330 [1.260, 1.406]` (80.7 / 98.0) | **`1.318 [1.250, 1.391]`** (80.3 / 98.2) | `2.514 [2.367, 2.668]` (40.0 / 86.5) |
| T2 (×1.5) | `3.906 [3.691, 4.119]` (24.8 / 60.2) | `2.090 [1.934, 2.252]` (63.3 / 87.9) | **`1.920 [1.779, 2.068]`** (64.1 / 90.2) | `4.021 [3.809, 4.230]` (24.0 / 56.1) |
| T3 (×2.25) | `5.766 [5.553, 5.975]` (10.4 / 28.1) | `4.197 [3.941, 4.455]` (34.4 / 54.3) | **`3.682 [3.445, 3.920]`** (38.5 / 62.9) | `6.605 [6.420, 6.789]` (7.4 / 15.2) |
| T4 (×3.375) | `7.553 [7.441, 7.656]` (1.4 / 3.5) | `6.459 [6.242, 6.674]` (12.9 / 20.1) | **`6.395 [6.184, 6.611]`** (10.0 / 20.7) | `7.615 [7.490, 7.727]` (2.9 / 4.7) |

**Reference decoding (`greedy` joint argmax, avg placement with 95% CI)**:

| Tier | `S-200` | `L-575` | `L-600` | `rung1_v2-875` (flat) |
|---|---|---|---|---|
| T0 (bots) | `2.572 [2.449, 2.699]` | `1.668 [1.578, 1.764]` | `1.596 [1.523, 1.672]` | `6.121 [5.932, 6.309]` |
| T1 (×1.0) | `2.451 [2.299, 2.605]` | `1.361 [1.289, 1.441]` | `1.428 [1.346, 1.518]` | `6.094 [5.869, 6.309]` |
| T2 (×1.5) | `3.412 [3.219, 3.611]` | `2.072 [1.914, 2.234]` | `1.922 [1.779, 2.070]` | `7.330 [7.172, 7.477]` |
| T3 (×2.25) | `5.408 [5.188, 5.629]` | `4.033 [3.783, 4.287]` | `3.740 [3.502, 3.979]` | `7.924 [7.875, 7.965]` |
| T4 (×3.375) | `7.182 [7.025, 7.328]` | `6.512 [6.291, 6.719]` | `6.623 [6.424, 6.818]` | `7.965 [7.930, 7.988]` |

**Paired R1 diffs (`sample`, `L-600` minus comparator; negative = `L-600` better, `n = 512`)**:
- `L-600 vs S-200`: T0 `-1.160 [-1.320, -1.006]`, T1 `-1.055 [-1.236, -0.883]`, T2 `-1.986 [-2.221, -1.750]`, T3 `-2.084 [-2.389, -1.777]`, T4 `-1.158 [-1.389, -0.922]` (all 5 tiers significant).
- `L-600 vs L-575`: T0 `-0.088 [-0.213, +0.037]`, T1 `-0.012 [-0.115, +0.088]`, T2 `-0.170 [-0.357, +0.023]`, **T3 `-0.516 [-0.834, -0.199]` (significant)**, T4 `-0.064 [-0.338, +0.209]`.
- `L-600 vs rung1_v2-875`: T0 `-1.156 [-1.316, -0.998]`, T1 `-1.195 [-1.363, -1.033]`, T2 `-2.102 [-2.355, -1.838]`, T3 `-2.924 [-3.223, -2.625]`, T4 `-1.221 [-1.459, -0.975]` (all 5 tiers significant).
- **Note on T4 ladder steepness (`n=512` vs `n=16` smoke)**: At `n=512`, `L-600` achieves `6.395 [6.184, 6.611]` with `10.0%` Top1 and `20.7%` Top4 (whereas `S-200` is `7.553`, `1.4%` Top1 / `3.5%` Top4). T4 is challenging with clear separation and substantial headroom rather than unwinnable.

### 5.2 R2 Split TavernBench (288 tasks, 95% Wilson CI, `fallback = 0`)

| Model | Mode | Decision Acc | Full Play Acc | Policy-Map (80) | Value-Rank (152) | Engine-Combat (56) |
|---|---|---:|---:|---|---|---|
| `S-200` | `network` | 37.39% | 52.00% | `35/80` (`43.8% [33.4, 54.7]`) | `54/152` (`35.5% [28.4, 43.4]`) | `56/56` (`100%`) |
| `L-575` | `network` | 28.38% | 45.09% | `17/80` (`21.2% [13.7, 31.4]`) | `43/152` (`28.3% [21.7, 35.9]`) | `56/56` (`100%`) |
| `L-600` | `network` | 32.53% | 48.28% | `20/80` (`25.0% [16.8, 35.5]`) | `50/152` (`32.9% [25.9, 40.7]`) | `56/56` (`100%`) |
| `rung1_v2-875` | `network` | 37.33% | 51.95% | `28/80` (`35.0% [25.5, 45.9]`) | `57/152` (`37.5% [30.2, 45.4]`) | `56/56` (`100%`) |
| `S-200` | `lookahead` | 85.21% | 88.66% | `35/80` (`43.8% [33.4, 54.7]`) | `142/152` (`93.4% [88.3, 96.4]`) | `56/56` (`100%`) |
| `L-575` | `lookahead` | 82.18% | 86.34% | `17/80` (`21.2% [13.7, 31.4]`) | `142/152` (`93.4% [88.3, 96.4]`) | `56/56` (`100%`) |
| `L-600` | `lookahead` | 83.08% | 87.03% | `20/80` (`25.0% [16.8, 35.5]`) | `143/152` (`94.1% [89.1, 96.9]`) | `56/56` (`100%`) |
| `rung1_v2-875` | `lookahead` | 83.53% | 87.37% | `28/80` (`35.0% [25.5, 45.9]`) | `142/152` (`93.4% [88.3, 96.4]`) | `56/56` (`100%`) |

- **Policy-Map paired McNemar (`network`, 80 tasks)**: `L-600 (20/80) vs S-200 (35/80)`: `b01=22, b10=7, p=0.00813` (statistically significant drop); `L-600 vs L-575 (17/80)`: `b01=5, b10=8, p=0.581`; `L-600 vs rung1_v2-875 (28/80)`: `b01=14, b10=6, p=0.115`.

### 5.3 R3 Arena Leaderboard (`n = 256` tables, `sample`, `SEEDSET_ACCEPT = 30_000`)

| Rank | Model | OpenSkill μ | σ | Conservative (μ−3σ) | Seats | Avg Place | Top1% | Top4% | Role |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `L-600_accept` | `32.242` | `2.090` | **`25.971`** | 512 | `3.449` | `16.8%` | `73.2%` | Stage 2B init |
| 2 | `L-575` | `29.551` | `2.086` | `23.292` | 512 | `3.559` | `18.9%` | `68.8%` | `HELD_OUT` (Stage 2 acceptance ref) |
| 3 | `S-200` | `21.078` | `2.073` | `14.858` | 512 | `5.250` | `5.5%` | `34.0%` | `HELD_OUT` |
| 4 | `rung1_v2-875` | `17.084` | `2.168` | `10.580` | 512 | `5.742` | `8.8%` | `24.0%` | `HELD_OUT` |

- `L-600_accept` conservative margin over `HELD_OUT`: `+2.679` vs `L-575`, `+11.113` vs `S-200`, `+15.391` vs `rung1_v2-875`.

### 5.4 2-GPU DDP Iteration Profiling (`2 × RTX 4090`, FP32, steady-state iters 2–3)

| Config | `mean_iter_s` | Collected dec/s | Aligned samp/s | Rollout % | Update % | `env_step` | `obs_encode` | `inference` | `rollout_other` | `backward` | `optimizer` | `ddp_sync` | `update_other` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `small` (3M, 32k/iter) | `6.94s` | `5,587` | `5,315` | `70.5%` | `29.5%` | `29.8%` | `2.5%` | `23.7%` | `14.6%` | `9.9%` | `0.1%` | `2.3%` | `17.2%` |
| `paper18m` (18M, 65k/iter) | `22.71s` | `3,900` | `3,788` | `42.9%` | **`57.1%`** | `14.7%` | `1.3%` | `17.6%` | `9.4%` | **`25.3%`** | `0.2%` | `1.6%` | **`30.0%`** |

- **`paper18m` bottleneck diagnosis**: `model_and_update_frac = 73.0%` (`update_other` 30.0% + `backward` 25.3% + `inference` 17.6% + `optimizer` 0.2%), with `torch.profiler` top CUDA ops dominated by FP32 GEMM (`aten::addmm`, `ampere_sgemm_128x128_tn`, `aten::mm`). Unlike `small` (rollout-bound at 70.5%), `paper18m` is clearly **GPU FP32 compute-bound**, making `bf16` + `torch.compile` (spec §5.5 ablation #5, keeping master weights/logits/loss/ratio in fp32) high-leverage for 18M training.

---

## 6. Stage 2B Milestone B1 Empirical Diagnostics & Precision Decision (2026-12-05, `b18fd1f`)

Archived in `results/stage2b_b1/r2_dual_readout.json` and `results/stage2b_b1/precision_bench.json` (zero fallbacks, zero NaNs, `TavernGym 37.0.2.256589`).

### 6.1 R2 Dual Readout (`scalar` vs `-E[placement]`, all 288 tasks) & Policy-Map Breakdown

| Model | Decision Acc (`scalar` → `placement`) | Value-Rank (`scalar` → `placement`) | Policy-Map (80) | `D2` / `D4` | `N1` / `N2` | `E3` `mean_graded` (`scalar` → `placement`) |
|---|---|---|---|---|---|---|
| `S-200` | `37.39% → 39.02%` | `54/152 → 57/152` (`+3`) | `35/80` (`43.8%`) | `50.0%` / `56.2%` | `37.9%` / `40.7%` | `0.227 → 0.227` |
| `L-600` | `32.53% → 31.99%` | `50/152 → 49/152` (`-1`) | `20/80` (`25.0%`) | `50.0%` / `37.5%` | **`17.2%` / `18.5%`** | **`0.002 → 0.186`** |
| `L-575` | `28.38% → 26.75%` | `43/152 → 40/152` (`-3`) | `17/80` (`21.2%`) | `50.0%` / `43.8%` | `10.3%` / `11.1%` | `0.146 → 0.263` |
| `rung1_v2-875` | `37.33% → 36.24%` | `57/152 → 55/152` (`-2`) | `28/80` (`35.0%`) | `37.5%` / `43.8%` | `24.1%` / `40.7%` | `0.333 → 0.369` |

- **Value-Rank readout hypothesis refuted**: switching from `scalar V(s)` to `-E[placement]` does not rescue `L-600` (`50 → 49/152`).
- **Policy-Map collapse localized**: across all 80 Policy-Map tasks there are **zero** multi-action-to-same-answer duplicates (`n_with_duplicate_answers = 0`). Of `L-600`'s `-15` deficit vs `S-200` (`20/80` vs `35/80`), **`-12` tasks concentrate in `N1` (`-6`) and `N2` (`-6`)**, while `D2` ties (`50.0%`). On `E3` economy tasks, `L-600`'s scalar value head degrades to `mean_graded = 0.002` (vs `0.186` from `placement_head`). This confirms late-Stage-1 low-entropy weak-opponent overfitting as the primary target for Stage 2B's PFSP pool + KL Anchor + LR warmup.

### 6.2 18M 4-Cell Precision × Compile Benchmark (`2 × RTX 4090 DDP`, 30 iters/cell, `lr = 7.5e-5`)

| Cell | Steady iter (s) | Steady aligned (samp/s) | 400-iter amortized speedup | `max_first_mb_ratio_err` | `mean_kl_vs_fp32` | `p99_kl_vs_fp32` | `bf16_to_master_ratio` | Parity Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`fp32_eager`** | `19.20s` | `4,095` | **`1.00×`** | `1.43e-6` | `0.0` | `0.0` | `55.1%` | **PASS** |
| `fp32_compile` | `20.30s` | `3,987` | `0.97×` | `1.19e-6` | `0.0` | `0.0` | `54.2%` | PASS |
| `bf16_eager` | `13.74s` | `6,130` | `1.50×` | **`3.02e-3`** | `4.12e-8` | `5.52e-8` | `53.3%` | **FAIL** (ratio gate) |
| `bf16_compile` | `12.44s` | `6,376` | `1.54×` | **`2.66e-3`** | `8.48e-8` | `1.12e-7` | `52.0%` | **FAIL** (ratio gate) |

- **`torch.compile` eliminated**: `fp32_compile` is slower than `fp32_eager` (`0.97×`, `166s` cold start) and `bf16_compile` adds only `+2.6%` amortized over `bf16_eager` while doubling cold start (`133s` vs `68s`).
- **Precision decision locked (`fp32_eager`)**: `bf16_eager` achieves `1.50×` speedup with `mean_kl_vs_fp32 = 4.12e-8` and `0` NaNs, but variable-batch rollout vs fixed `micro_bs = 512` update under 7-bit BF16 mantissa yields `max_first_mb_ratio_err = 3.02e-3 > 1e-4`, failing the pre-registered `< 1e-4` parity gate. Per user decision, Stage 2B Run 1 and ablations lock **`precision: fp32, compile: false`** (400 iters ≈ 2.5–3 hours on 2 × RTX 4090, preserving strict `< 1e-4` on-policy parity and zero low-LR warmup rounding risk).

---

## 7. Stage 2B Run 1 (0–800 Iters), `R1-v0` Audit, and 6× Small Ablations (2026-12-06)

Archived in `results/stage2b_run1/run1_eval_summary.json`, `results/stage2b_audit/r1v0_audit.json`, and `results/stage2b_ablations/small_ablations_summary.json` (`TavernGym 37.0.2.256589`, `4 × RTX 4090`, learner strictly `fp32_eager`).

### 7.1 Stage 2B Run 1 (`stage2b_run1_paper18m`, 800 iters, 52.43M aligned decisions, `2/4/2/0` PFSP + KL Anchor)
- **Training runtime & stability**:
  - Iters 1–400 (`fp32` snapshots) + seamless `--resume` iters 401–800 (`wave_max_snapshots=2, snapshot_precision="bf16"` via PR #26, cutting iter time ~2× while keeping learner strictly `fp32_eager`). Total elapsed: `25,810s` (`7h 10m 10s`).
  - **Numerical invariants**: `0` NaNs across all 800 iters; iter-1 zero-update KL anchor `kl_anchor_first_mb < 1e-6`; max `first_mb_ratio_max_err = 1.05e-5 < 1e-4`.
  - **Late-stage KL spike post-mortem (`it 701–702`)**: Two isolated high-curvature gradient spikes (`grad_norm` `0.843` / `0.780` vs steady-state `~0.15`) triggered the lockstep KL circuit breaker (`kl_aborted=1`, `opt_steps=1, 2`), preventing bad weight updates. Policy recovered cleanly by `it 704` with zero lasting degradation (`it 651–699` vs `it 751–800`: train place `3.357` vs `3.371`, `EV` `0.648` vs `0.648`, PFSP win rate vs `init` rose to `68.0%`). Directly motivated tightening `grad_norm_clip=0.5` and adding optional late cosine LR decay (`7.5e-5 -> 3.0e-5`, iters 400–800) in Stage 2C (PR #28).
- **External 3-Ruler Trajectory (`SEEDSET_SELECT`, `n = 512` games/tier R1, 288-task R2, `n = 256` tables R3 vs `HELD_OUT L-575`; `truncated = 0`, `inject_fail = 0`, `fallback = 0` across all 32 checkpoints)**:

| Checkpoint | R1 T0 (s) | R1 T2 (s) | R1 T3 (s / g) | R1 T4 (s / g) | R2 Dec% | R2 Policy-Map (80) | R3 vs `L-575` (cand μ−3σ) |
|---|---:|---:|---|---|---:|---|---:|
| `L-600` (Stage 1 baseline, accept) | `1.59` | `1.92` | `3.68 / 3.74` | `6.40 / 6.62` | `32.5%` | `20/80` (`25.0%`) | `+2.68` (`25.97`) |
| `step 100` | `1.47` | `1.75` | `3.30 / 3.39` | `6.19 / 6.10` | `30.2%` | `25/80` (`31.2%`) | `+4.85` (`28.21`) |
| `step 200` | `1.43` | `1.58` | `3.20 / 3.09` | `6.28 / 5.78` | `28.3%` | `21/80` (`26.2%`) | `+5.61` (`28.71`) |
| `step 300` | `1.37` | `1.62` | `3.04 / 2.90` | `5.97 / 5.92` | `32.7%` | `24/80` (`30.0%`) | `+11.30` (`32.16`) |
| `step 400` | `1.35` | `1.55` | `2.94 / 2.87` | `5.59 / 5.80` | `32.5%` | `25/80` (`31.2%`) | `+7.52` (`32.26`) |
| `step 500` | `1.37` | `1.40` | `2.97 / 2.83` | `5.62 / 5.68` | `29.8%` | `26/80` (`32.5%`) | `+9.35` (`30.72`) |
| `step 550` (best greedy T3/T4) | `1.34` | `1.45` | `2.82 /` **`2.57`** | `5.60 /` **`5.43`** | `30.9%` | `25/80` (`31.2%`) | `+13.49` (`34.37`) |
| `step 600` | **`1.31`** | `1.43` | `2.72 / 2.70` | `5.60 / 5.53` | `30.7%` | `24/80` (`30.0%`) | `+13.70` (`33.40`) |
| `step 650` (best R3) | `1.37` | `1.47` | `2.85 / 2.67` | `5.58 / 5.80` | `31.6%` | `20/80` (`25.0%`) | **`+16.99`** (`36.54`) |
| `step 700` | `1.36` | `1.46` | `2.87 / 2.73` | `5.61 / 5.62` | `34.5%` | `23/80` (`28.7%`) | `+11.54` (`32.34`) |
| `step 725` (best sample T3) | `1.34` | **`1.36`** | **`2.70`** `/ 2.68` | `5.73 / 5.68` | `33.8%` | `25/80` (`31.2%`) | `+11.76` (`33.58`) |
| `step 750` (best R2 dec) | `1.32` | `1.41` | `2.77 / 2.77` | `5.61 / 5.56` | **`36.9%`** | `25/80` (`31.2%`) | `+10.33` (`31.80`) |
| `step 800` (best Policy-Map) | `1.32` | `1.42` | `2.79 / 2.62` | `5.81 / 5.61` | `33.0%` | **`32/80` (`40.0%`)** | `+11.72` (`34.33`) |

- **Key Stage 2B Run 1 findings**:
  1. **Massive cross-axis strength gain over `L-600`**: T3 improved by **~1.0 full placement** (`3.68 -> 2.70` sample, `3.74 -> 2.57` greedy), T4 improved by **~0.85–1.2 placements** (`6.40 -> 5.54` sample at `step 575`, `6.62 -> 5.43` greedy at `step 550`), R3 conservative margin over held-out `L-575` grew up to **6.3×** (`+2.68 -> +16.99` at `step 650`, `+11.72` at `step 800`), and R2 Policy-Map rose from `20/80 (25.0%)` to **`32/80 (40.0%, 95% CI [30.0%, 51.0%])`** at `step 800`.
  2. **Empirical plateau around `step 550–800` confirms need for Stage 2C**: Under `2/4/2/0` (PFSP snapshots + weak engine bots only), T3 plateaus around `2.70–2.87` and T4 around `5.54–5.83` because the training lobby lacks T3/T4-level external tempo pressure. Warm-starting Stage 2C (`2/2/1/3` adaptive calibrated library) from `slim_step_00000800.pt` (with `R2C` library seeded from Run 1 checkpoints + bots) directly targets this ceiling.

### 7.2 `R1-v0` Pre-Stage-2C Library Audit (`results/stage2b_audit/r1v0_audit.json`)
- **Zero train/exam leakage**: `split_overlap_seeds = 0` (`train`: 140,669 entries / 1,558 seeds; `exam`: 39,920 entries / 442 seeds).
- **Hidden player counter gap identified & fixed in PR #28**: Legacy `R1-v0` copied only `["board", "hand", "tier"]`, leaving 63 player-level keys (including nested `stats` counters `gem_atk`, `undead_atk`, `beetle_atk`, `spell_atk`) retaining stale host state (`retained_host_count = 63`). Stage 2C (`PR #28`) captures `stats` (`include_stats=True`) and per-key resets omitted host counters (`reset_host_stats=True`).
- **High-tier diversity bottleneck identified & addressed in PR #28**: `min_Neff` across turns 1–15 was `T1=34.97`, `T2=50.93`, `T3=18.80`, `T4=8.38` (`max_top8_entry_share=0.973` on early turns). Stage 2C adds `collect_policy_entries` (`scripts/build_stage2c_library.py`) to enrich T3/T4 pool diversity with strong non-`HELD_OUT` policy trajectories and widens `library_k_nearest = 32`.

### 7.3 Small Single-Variable Ablations (`results/stage2b_ablations/small_ablations_summary.json`, 2 GPUs × 200 iters, 2 seeds/arm)

| Arm | Config Delta vs `base` | Seed 42 Tail-20 Place (Top4 / EV / `n_ent`) | Seed 1042 Tail-20 Place (Top4 / EV / `n_ent`) | **2-Seed Mean Place** | **2-Seed Mean EV** | Safety (`NaN / KL_ab / max ratio_err`) |
|---|---|---|---:|---:|---:|---|
| **`base`** | `gae_lambda=0.995`, `entropy_mode=joint` | `3.558` (`69.1%` / `0.571` / `0.420`) | `3.498` (`70.0%` / `0.562` / `0.451`) | **`3.528`** | **`0.567`** | `0 / 0 / 2.86e-6` |
| `lam1` | `gae_lambda=1.0` (MC returns) | `3.762` (`64.9%` / `0.340` / `0.510`) | `3.671` (`66.3%` / `0.325` / `0.387`) | `3.717` (`+0.189` worse) | `0.333` (`-0.234`) | `0 / 0 / 3.34e-6` |
| `type_ent` | `entropy_mode=type_only` | `3.478` (`71.1%` / `0.543` / `0.298`) | `3.626` (`67.3%` / `0.514` / `0.353`) | `3.552` (`+0.024` worse) | `0.529` (`-0.038`) | `0 / 0 / 2.86e-6` |

- **Causal ablation decisions (locked for Stage 2C)**:
  1. **Reject `gae_lambda=1.0`**: Worse placement on **both** seeds (`+0.189` mean regression) and severe critic degradation (`EV: 0.567 -> 0.333`). Keep `gae_lambda=0.995`.
  2. **Keep `entropy_mode=joint`**: `type_only` sharply lowers `norm_entropy` (`0.436 -> 0.326`), reduces `EV` (`0.567 -> 0.529`), increases cross-seed variance (`0.148` vs `0.060`), and shows no mean placement win (`3.552` vs `3.528`).

---

## 8. Stage 2C Run 1 (0–800 Iters), `R2C` Library Audit, and Stage 2B 18M Controls (2026-12-07)

Archived in `results/stage2c_run1/run1_eval_summary.json`, `results/stage2c_audit/r2c_audit.json`, and `results/stage2b_controls/controls_summary.json` (`TavernGym 37.0.2.256589`, `4 × RTX 4090`, learner strictly `fp32_eager`). Independent unguided Codex (`xhigh`) RL dynamics diagnosis archived verbatim in `docs/audits/2026-12-07_codex_stage2c_rl_dynamics.md`.

### 8.1 Stage 2C Run 1 (`stage2c_run1_paper18m`, 800 iters, 52.43M aligned decisions, `2/2/1/3` Adaptive Calibrated Library)
- **Training runtime & stability**:
  - Warm-started from `stage2b_run1_paper18m slim_step_00000800.pt`, `grad_norm_clip=0.5`, cosine LR decay `7.5e-5 -> 3.0e-5` (iters 400–800), `library_k_nearest=32`, `library_copy_stats=true`, `library_reset_host_stats=true`. Total elapsed: `25,974.7s` (`7h 12m 55s`, ~`28.86 GPU·h`).
  - **Numerical & injection invariants**: `0` NaNs, **`0` KL aborts** across all 800 iters (eliminating Stage 2B's `it 701–702` spikes), `kl_anchor_first_mb_iter1 = 4.79e-9`, `max first_mb_ratio_max_err = 1.425e-5 < 1e-4`, `total_library_inject_fail = 0`, `min library_scale_in_half_to_two_rate = 99.83%`.
  - **Adaptive rung trajectory**: Stepped `T2.00 -> T2.25 (it 4) -> T2.50 (it 8) -> T2.75 (it 12) -> T3.00 (it 20) -> T3.25 (it 134)`, then held at `T3.25` through `it 800` (`332` non-overlapping 256-table windows: `331 hold`, `1 up`, `0 down`; mean of window means `3.5489`, range `3.2422–3.8398`; controller requires 2 consecutive windows with 95% CI upper bound `< 3.5`).
  - **Late-stage action telemetry**: `Move` rose from `5.73%` (`it 100`) to `10.02%` (`it 350`) and `15.17%` (`it 800`) while `cond_entropy_by_type["move"]` fell `1.670 -> 1.110`, `decisions_per_game` rose `315.9 -> 347.9`, `filter_cap_hits` rose `24,024 -> 42,153`, and Turn-10 `move_undo` rose `0.105` (`it 1–100`) to `0.951` (`it 651–800`). Meanwhile `Upgrade` per `EndTurn` remained stable (`0.212 -> 0.223`, raw fraction `1.01% -> 0.96%`).
- **External 3-Ruler Trajectory (`SEEDSET_SELECT`, frozen `R1-v0` exam library, `n = 512` games/tier R1, 288-task R2 `network`, `n = 256` tables R3 vs `HELD_OUT L-575`; `fallback = 0`, `inject_fail = 0` across all 8 milestones; `truncated = 1` at `step 450` T3 greedy `n = 511`, `0` across all other 79 cells)**:

| Checkpoint | R1 T0 (s / g) | R1 T2 (s / g) | R1 T3 (s / g) | R1 T4 (s / g) | R2 Dec% / Full% | R2 Policy-Map (80) / Value-Rank (152) | R3 vs `L-575` (cand μ−3σ) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `2B step 800` (init baseline) | `1.32 / -` | `1.42 / -` | `2.79 / 2.62` | `5.81 / 5.61` | `33.0% / -` | `40.0% (32/80)` / `-` | `+11.72` (`34.33`) |
| `2C step 450` | `1.27 / 1.26` | `1.29 / 1.33` | `2.73 / 2.58` | `5.48 / 5.29` | `35.0% / 50.2%` | `40.0%` / `33.6%` | `+12.68` (`34.13`) |
| `2C step 500` (best Policy-Map) | `1.26 / 1.22` | `1.34 / 1.32` | `2.46 / 2.43` | `5.34 / 5.35` | `37.0% / 51.7%` | **`43.8%` (35/80)** / `35.5%` | `+10.81` (`32.23`) |
| `2C step 550` | `1.28 / 1.29` | `1.32 / 1.33` | `2.42 / 2.47` | **`5.25`** `/ 5.20` | `33.9% / 49.4%` | `38.8%` / `32.9%` | `+13.34` (`34.08`) |
| `2C step 600` (best greedy T3) | `1.27 / 1.31` | `1.31 / 1.21` | `2.48 /` **`2.22`** | `5.38 / 5.48` | `32.6% / 48.3%` | `37.5%` / `31.6%` | `+13.23` (`33.24`) |
| `2C step 650` | `1.28 / 1.28` | `1.25 / 1.23` | `2.43 / 2.40` | `5.53 / 5.38` | `31.1% / 47.2%` | `37.5%` / `29.6%` | `+10.19` (`34.29`) |
| `2C step 700` | `1.29 / 1.25` | `1.32 / 1.30` | `2.53 / 2.45` | `5.34 / 5.20` | `33.5% / 49.0%` | `40.0%` / `32.2%` | `+11.65` (`32.93`) |
| `2C step 750` | `1.30 / 1.22` | `1.29 / 1.30` | `2.46 / 2.35` | `5.30 / 5.37` | `34.5% / 49.8%` | `37.5%` / `33.6%` | `+15.55` (`36.38`) |
| **`2C step 800`** (overall best) | `1.29 / 1.26` | `1.33 / 1.32` | **`2.35`** `/ 2.23` | `5.25 /` **`5.09`** | **`37.5% / 52.1%`** | `36.2%` (29/80) / **`37.5%`** | **`+16.01`** (`35.77`) |

- **Key Stage 2C `step 800` R1 diagnostics**:
  - Relative to init (`2B step 800`): T3 improved `-0.44 / -0.39` placements, T4 improved `-0.56 / -0.52` placements (`5.092 [4.830, 5.348]` greedy), R2 Decision reached an all-time high `37.46%` (Value-Rank `37.50%`), and R3 margin gained `+4.29` (`+11.72 -> +16.01`).
  - Turn-by-turn T4 greedy survival drop concentrates at Turn 8 -> Turn 10 (`476/512 -> 311/512`, vs T3 greedy `507 -> 483`); Turn 12 survivors average `board_stats = 1,355.8`, `tier = 3.34`, `move_undo = 2.460/turn` (vs `0.991` sample).

### 8.2 `R2C` Library Audit (`results/stage2c_audit/r2c_audit.json`)
- **Zero train/exam leakage**: `1,610` train source seeds vs `390` exam source seeds (`overlap = 0`).
- **Hidden `stats` round-trip verified**: Three sentinel counters cleared cleanly on host reset (`spell_atk` `4 -> 1`).
- **Diversity (`R2C` exam, `k=8`)**: Late turns rich (`T4 Turn 10/12 Neff = 361 / 373`), while early Turn-1 T4 `min_Neff = 8.73` (`max_top8_share = 0.951`).

### 8.3 Stage 2B 18M 100-Iter Controls (`results/stage2b_controls/controls_summary.json`, 4 GPUs × 100 iters, 6.55M decisions each)

| Arm (`init_from = L-600`) | Seat Mix & KL Anchor | Iters 81–100 Place / EV / `nH` / `Move%` | Step-100 R1 T2 (s / g) | Step-100 R1 T3 (s / g) | Step-100 R1 T4 (s / g) | Step-100 R2 Dec% (PM / VR) | Step-100 R3 vs `L-575` (table diff 95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|
| `stage2b_run1_paper18m` (ref it100) | `2/4/2/0` (PFSP), anchor `0.03` | `3.42 / ~0.64 / 0.148 / —` | `1.75 / 1.73` | `3.30 / 3.39` | `6.19 / 6.10` | `30.2%` (`25/80` / `44/152`) | `+4.85` (`-0.59 [-0.84, -0.35]`) |
| `stage2b_ctrl_4v4_paper18m` | `4/0/4/0` (no PFSP), anchor `0.03` | `2.695 / 0.612 / 0.165 / 6.3%` | **`1.63`** `/ 1.69` | `3.48 / 3.42` | `6.30 / 6.28` | **`31.0%`** (`23/80` / `47/152`) | `+6.15` (`-0.64 [-0.89, -0.38]`) |
| `stage2b_ctrl_no_anchor_paper18m` | `2/4/2/0` (PFSP), **no anchor** | `3.403 / 0.648 / 0.153 / 3.7%` | `1.82 / 1.64` | `3.49 / 3.39` | `6.22 / 6.10` | `27.4%` (`21/80` / `41/152`) | `+7.06` (`-0.69 [-0.95, -0.43]`) |

- **Verified 3-way paired comparisons (`SEEDSET_SELECT`, `n = 512` identical seeds R1 / 288-task R2, `truncated = 0`, `inject_fail = 0`, `fallback = 0` across all cells)**:
  - **PFSP effect at 100 iters (`run1_s100 - ctrl_4v4`)**: 0/10 R1 cells reach 95% significance (T3 sample `-0.176 [-0.461, +0.109]`, T4 greedy `-0.180 [-0.440, +0.088]`, T2 sample `+0.119 [-0.045, +0.281]`); R2 Policy-Map McNemar `5 vs 3` (`p = 0.727`), Value-Rank `19 vs 22` (`p = 0.755`). Notably `ctrl_4v4` still improved clearly over `L-600` (`T3 3.68 -> 3.48`, `R3 h2h -0.64`), confirming ~half of the first-100-iter jump reflects continued 4-GPU lower-LR (`7.5e-5`) optimization while PFSP only had `{init, it50}` active over the first 100 iters.
  - **KL Anchor effect at 100 iters (`run1_s100 - ctrl_no_anchor`)**: 0/10 R1 cells reach 95% significance (`T3 greedy 0.000`, `T4 greedy +0.002`, `T3 sample -0.188 [-0.484, +0.106]`) and `0` KL aborts without anchor (`max_grad_norm 0.309` vs `0.193`); however, `ctrl_no_anchor` had the lowest R2 accuracy (`27.42%` vs `30.17%` / `30.99%`; Policy-Map `0 vs 4` discordant vs `run1_s100`, `p = 0.125`) and lost significantly to `ctrl_4v4` on `T2 sample` (`+0.191 [+0.020, +0.367]`, 1 of 30 paired R1 tests).
  - **R3 table-level parity**: All three arms beat `L-575` by statistically indistinguishable table-mean margins (`-0.59`, `-0.64`, `-0.69` placements, 95% CI half-width `~0.26`), showing the OpenSkill conservative spread (`+4.85` vs `+6.15` vs `+7.06`) reflects sequential Plackett-Luce variance rather than a separated strength tier at `step 100`.

### 8.4 Stage 2D Mechanism A Offline Diagnostic (`results/stage2d_diag/diag_move_undo_2c800_T4_summary.json`, 2026-12-07)
- **Zero-training-cost 128-pair T4 diagnostic on frozen `stage2c_run1_paper18m slim_step_00000800.pt` (`SEEDSET_SELECT`, `truncated = 0`, `empty_fallback = 0`)**:
  - **`greedy` (`ctrl -> no_immediate_move_undo`)**: T4 placement `4.953 -> 5.305` (`+0.352 [-0.148, +0.836]`), Turn 8/10/12 alive `122/79/59 -> 122/75/51`, `decisions_per_game` `258.35 -> 247.87` (`-4.06%`), Turn 10/12 `actions_this_turn` `32.37/30.24 -> 32.21/32.55`, Turn 10/12 `move_undo` `1.873/2.373 -> 0.040/0.098` (`-97.9% / -95.9%`), `move_cap` hits `6,327 -> 5,664`.
  - **`sample` (`ctrl -> no_immediate_move_undo`)**: T4 placement `5.586 -> 5.133` (`-0.453 [-1.023, +0.094]`), Turn 8/10/12 alive `119/68/49 -> 119/72/58`, `decisions_per_game` `226.12 -> 239.06` (`+5.72%`), Turn 10/12 `actions_this_turn` `29.68/28.55 -> 29.53/30.50`, Turn 10/12 `move_undo` `0.941/0.898 -> 0.125/0.190` (`-86.7% / -78.9%`), `move_cap` hits `3,923 -> 4,680`.
- **Double-blind cross-model verdict (`docs/audits/2026-12-07_cross_model_stage2d_mA_diag.md`)**: **Skip Stage 2D-A dual-arm training** (`no_immediate_move_undo` kept at `False`). Under the 14-group factored action head (`model.py:343-353`, `eval_r1.py:211-215`), masking 1–2 inverse Move targets out of ~40 legal Moves leaves `exp(type_logits[MOVE])` mathematically invariant in `sample` and routes probability mass to substitute Moves until `move_cap=6` fires. Pivoted directly to **Stage 2D Mechanism B (`75% T3.25 + 25% T3.75` vs `100% T3.25` dual-arm 100-iter matched experiment)** before transitioning to Stage 3 (37.2 Season 15).

### 8.5 Stage 2D Mechanism B Dual-Arm 100-Iter Experiment & 37.0.2 Closure (`results/stage2d_mB/stage2d_mB_summary.json`, 2026-12-07)
- **Strict single-variable setup (`init_from = 2C-800`, 4 × RTX 4090 FP32, 100 iters = 6.55M aligned decisions/arm, `lr=3.0e-5`, `kl_anchor=0.03 (hold=25, end=100)`, `seed=42`)**:
  - Manifest diff verified bit-identical except `mix_library_rung_mix` (`75% T3.25 + 25% T3.75` vs `100% T3.25`) and `mix_library_initial_rung` (`3.375` vs `3.25`).
  - Telemetry parity: `100/100` unique iters each (`mix` resumed cleanly at iter 50 after GPU preemption), `non_exact_iters = 0` (`9,600/3,200` vs `12,800/0`), `max_first_mb_ratio_err <= 9.54e-6`, `0` NaN, `0` KL aborts, `0` inject_fail, `0` empty_fallback.
- **Frozen 3-Ruler Paired Results (`SEEDSET_SELECT`, `n=512`/tier R1, 288-task R2 `network`, 256-table R3, 100% eval config parity across `2C-800`, `ctrl325`, `mix325_375`)**:

| Arm | R1 T3 (s / g) | R1 T4 (s / g) | T4 Turn-10 Alive (s / g) | T4 Turn-12 Tier (s / g) | R2 Dec% / Micro% (`VR` / `PM`) | R3 Cand Mean (vs `L-575`) |
|---|---:|---:|---:|---:|---:|---:|
| **`2C-800` (Parent & 37.0.2 Champion)** | `2.350 /` **`2.229`** | `5.252 /` **`5.092`** | `292 /` **`311`** | `3.52 / 3.34` | **`37.46%` / `49.31%`** (`57` / `29`) | `2.479` (**`-1.709`**) |
| `ctrl325` (`100% T3.25`, step 100) | `2.332 / 2.238` | `5.324 / 5.184` | `299 / 300` | `3.55 / 3.41` | `36.41%` / `49.31%` (`54` / `32`) | `2.449` (`-1.490`) |
| `mix325_375` (`75/25`, step 100) | **`2.238`** `/ 2.230` | **`5.242`** `/ 5.283` | `288 / 300` | `3.45 / 3.25` | `34.63%` / `47.57%` (`52` / `29`) | **`2.424`** (`-1.633`) |

- **Double-blind cross-model verdict (`docs/audits/2026-12-07_cross_model_stage2d_mB.md`)**:
  1. **Null primary result**: All 4 T3/T4 paired CIs (`mix − ctrl` and `mix − 2C-800`) cross zero (`T4_greedy +0.100 [-0.227, +0.414]`, `T4_sample -0.082 [-0.398, +0.232]`, `T3_greedy -0.008 [-0.231, +0.213]`, `T3_sample -0.094 [-0.332, +0.141]`); R2 McNemar NS (`p=0.473` / `p=0.359`, net `-5` vs `2C-800` all in `value_rank`); R3 paired cross-arm diffs cross zero (`-0.025 [-0.182, +0.131]`).
  2. **Consistent behavioral shift without scaling breakthrough**: `mix325_375` stayed lower-tier at Turn 12 across all 4 T3/T4 cells (`-0.073` to `-0.155` tier vs `ctrl325`), confirming that a 100-iter (6.55M decisions) difficulty bump on an un-scaled `text_emb=0` baseline nudges low-tier tempo rather than unlocking Tier 5–6 late-game scaling.
  3. **37.0.2 Closure Decision**: Freeze `stage2c_run1_paper18m slim_step_00000800.pt` (`2C-800`) as the canonical 37.0.2 baseline; skip high-power `SEEDSET_ACCEPT` follow-up and close 37.0.2 experimentation in favor of Stage 3 (`37.2` foundation overhaul — see `docs/PROJECT_GUIDE_ZH.md` and `docs/STAGE3_BLUEPRINT_37_2.md`).

---

## 9. Stage 3 (Patch 37.2) Foundation Verification & 4×RTX 4090 Benchmark (2026-12-08)

All Stage 3 foundation milestones (`S3-M0`, `S3-M1a`, `S3-M1b`) were verified on both the Windows development machine and `node01` (`4 × RTX 4090 48 GB`, `main@f71a392`, `openskill 6.2.0`, `pip check` clean).

### 9.1 S3-M0 (Engine 37.2) & S3-M1a (Real Card Rule-Text Embeddings)
- **Pinned 37.2 engine**: `PrentendYan/taverngym-37.2` (MIT) @ `90ee2b55bb6c8ac8a2890316378116adac5b221d` (`N_CARDS=4288`, `OBS_FLOATS=3227`, `OBS_CARDS=124`, `N_ACTIONS=245`, `source_hash=2151d60ffc08a9a6`).
  - Upstream Rust unit tests: **1,411 passed, 0 failed** on both machines; `test_observe_into.py`: **3 passed, 0 failed** on both.
  - `scripts/verify_engine_37_2.py`: `PASS` on both machines (`supports_preset_37_2=true`, `observe_into` exact bit parity, Timewarp/Resilient/Mission active, Rust `LibrarySpec` `lib_errors=0`, `fallbacks=0`, single-thread vs multi-thread exact match).
- **Offline 37.2 rule-text embeddings (`card_text_emb_37_2.npy`)**:
  - Built with `BAAI/bge-small-en-v1.5` (`TEXT_FORMAT_VERSION="v2_rich_rule_text"`) on both Windows and `node01` (`4288 × 384`, `float32`, row 0 exact zero, **4,287/4,287 = 100.0%** real cards non-zero, `sim_catalog_sha256=310a877b292a8442a21404c004e9eda2431e61274b99a732934caf34e71eb183`, strict sibling `.manifest.json` + SHA-256 verification passed).
- **Full unit test suite**: **416 passed, 0 failed** locally in `autoHeartStoneTavern372` (`pytest -v`).

### 9.2 S3-M1b 4×RTX 4090 DDP Throughput & Precision Benchmark (`main@f71a392`)
- **Setup**: `4 × RTX 4090 48 GB` DDP (`scripts/bench_stage3_throughput.py`), identical 18M initial weights, `preset="37.2"`, real `card_text_emb_37_2.npy`, 6 iterations per cell (2 warmup + 4 steady-state measured). All 4 cells passed the script's numerical gates (`0` NaNs, `0` fuses).

| Config | 4-GPU Throughput (dec/s) | Est. dec/hr | Est. hrs / 310M Stage | Speedup vs Legacy | Peak VRAM / GPU | First-MB Max `\|ratio - 1\|` | Gate Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `legacy_fp32_wave32` (32 games, mb=512, FP32) | `3,715.9` | `13.38M` | `23.17 h` | `1.00×` | `6.28 GiB` | `9.54e-7` | PASS (strict `< 1e-4`) |
| **`s3_tf32_fs256_mb2048` (256 games, mb=2048, FP32+TF32)** | **`11,156.1`** | **`40.16M`** | **`7.72 h`** | **`3.00×`** | **`23.64 GiB`** | **`1.43e-6`** | **PASS (strict `< 1e-4`) — LOCKED DEFAULT** |
| `s3_bf16_fs256_mb2048` (256 games, mb=2048, BF16) | `14,317.9` | `51.54M` | `6.01 h` | `3.85×` | `13.95 GiB` | `1.89e-3` | PASS (low-prec KL gate) — Optional Fast |
| `s3_bf16_fs512_mb4096` (512 games, mb=4096, BF16) | `13,877.7` | `49.96M` | `6.20 h` | `3.73×` | `27.34 GiB` | `2.15e-3` | PASS (eliminated: slower + 2× VRAM) |

- **Locked Stage 3 Training Preset (User Decision)**:
  - **Default**: **`s3_tf32_fs256_mb2048`** (`fixed_step`, `256 games/rank × 256 steps`, `micro_batch_size=2048`, `FP32 + TF32`) — delivers an exact **3.00×** throughput jump (`40.16M dec/hr`, ~`7.72 h` per 310M-decision stage) while maintaining strict `< 1e-4` on-policy parity (`1.43e-6`) and comfortable VRAM headroom (`23.64 GiB / 48 GiB`).
  - **Optional Fast Preset**: `s3_bf16_fs256_mb2048` (`3.85×`, `51.54M dec/hr`, `13.95 GiB/GPU`) remains verified and available if even higher scale is needed after a short stability check.
  - **Eliminated**: `512 games/rank` (`mb=4096`) slightly regresses throughput (`14,317.9 -> 13,877.7 dec/s`) while nearly doubling VRAM (`27.34 GiB`).

### 9.3 S3-M2 Production 37.2 Rust Library Build & 2.1M-Decision A/B Infrastructure Trial (`main@8db10d3`, 2026-12-08)
- **Production 37.2 Rust Library & Frozen Exam (`node01`, `scripts/build_stage3_library.py`)**:
  - Training pool: `1,600` bot seeds, `144,662` entries; Frozen exam pool: `400` bot seeds, `36,011` entries; split overlap = `0` seeds; all `T1..T5` verified with `rust_lib_errors = 0`, `fallbacks = 0`, `dropped_trinkets = 0`, `dropped_secrets = 0`.
- **4×RTX 4090 Paired Trial (`s3_m2_ab_linear` vs `s3_m2_ab_firstplace`, 8 iters = `2,097,152` decisions/arm, `TF32 · 256×256 · micro_batch=2048`, `50% T2 + 50% T3` Rust library, from random init)**:
  - **Infrastructure PASS**: Steady-state throughput **`11,503 ～ 12,376 dec/s`** (`41.4M ～ 44.6M dec/hr` — **zero slowdown** vs S3-M1b bare-bots `11,156 dec/s`); `rust_lib_errors = 0`, `dropped_trinkets = 0`, `dropped_secrets = 0` across all 16 training iterations and `6,144` frozen exam games (`R1-37.2 T0..T5` × 256 games × `sample/greedy`) + `288` `R2` tasks (`fallback_count = 0`); `first_mb_ratio_max_err = 5.96e-7 ～ 9.54e-7`; `reward_alpha` annealed `0.000 → 1.000` on schedule; `v_vs_aux_reward_mae` converged `0.355 → 0.016 ～ 0.037`.
  - **Critical Curriculum Finding (Cold-Start Reward Starvation)**: Dropping a randomly initialized 18M policy directly into `1v7` against `T2/T3` Rust opponents yields `avg_placement = 7.998 ～ 7.999` (`99.9%` 8th place, `top1 = 0%`, `top4 = 0%`) across all 8 iterations (`explained_variance = -0.12 ～ -3.22`, `placement_acc = 99.9%` by predicting 8th place constantly; frozen exam `T1..T5 = 8.000`, `T0 = 7.980` vs `7.996`, `R2 decision = 17.55%` vs `17.66%`).
  - **Action Taken**: Split Stage 3 training into **S3-M3a** (multi-seat `fixed_step` `mode="mixed"` 4v4 warmup for `~52.4M` decisions, `configs/ppo_stage3_m3a_warmup_paper18m.yaml`, giving immediate 1–8 placement spread from iteration 1 as proven in `paper18m_stage1`) → **S3-M2 First-Place A/B Verification** initialized from the warmed-up `S3-M3a` checkpoint → **S3-M3b** main Rust-library training (`configs/ppo_stage3_main_paper18m.yaml --init-from <s3_m3a_ckpt>`).

### 9.4 S3-M3a 37.2 4v4 Fixed-Step Warmup (`s3_m3a_warmup_paper18m`, `main@406ac66`, 2026-12-08)
- **Setup**: `4 × RTX 4090`, `preset="37.2"`, real `card_text_emb_37_2.npy` (`4,287/4,287`), `mode="mixed"` (`4v4`), `rollout_mode="fixed_step"`, `128 games/rank × 256 steps`, `200` iters = `52,428,800` decisions (`0` NaNs, `0` KL aborts).
- **Training Trajectory**: `avg_placement` (4 learner seats vs 4 bots; theoretical sweep floor = `2.500`) improved monotonically from `6.521` (iter 1) → `5.809` (iter 25) → `4.851` (iter 50) → `3.539` (iter 75) → `3.278` (iter 100) → `2.998` (iter 125) → `2.800` (iter 150) → **`2.757`** (iter 200; `Top4 = 88.26%`, `Top1 = 23.89%` = 95.6% combined learner table wins, `EV = +0.743`, `entropy = 1.381`, `kl = 0.0018`).
- **Frozen 37.2 Evaluation Suite (`SEEDSET_ACCEPT`, `n=256`/tier × `sample/greedy` = `24,576` exam games + `2,304` R2 tasks across 8 milestones; `rust_lib_errors = 0`, `dropped_trinkets = 0`, `dropped_secrets = 0`, `r2_fallback = 0`)**:

| Step | Decisions | `T0` (s / g) | `T1` (s / g) | `T2` (s / g) | `T3` (s / g) | `T4` (s / g) | `T5` (s / g) | `T2` Top1 / Top4 (s) | `T3` Top1 / Top4 (s) | `R2` Dec (`PM` / `VR`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `25` | `6.55M` | `6.35 / 5.82` | `6.86 / 6.49` | `7.70 / 7.50` | `7.91 / 7.91` | `8.00 / 7.99` | `8.00 / 8.00` | `0.0% / 0.0%` | `0.0% / 0.4%` | `31.6%` (`33.8%` / `31.6%`) |
| `50` | `13.11M` | `4.67 / 4.02` | `5.05 / 4.65` | `6.75 / 5.98` | `7.80 / 7.58` | `7.98 / 7.94` | `8.00 / 8.00` | `1.2% / 10.2%` | `0.0% / 0.4%` | `33.9%` (`23.8%` / `36.2%`) |
| `75` | `19.66M` | `2.80 / 2.65` | `2.86 / 2.48` | `4.71 / 4.50` | `6.93 / 6.86` | `7.93 / 7.96` | `8.00 / 8.00` | `17.2% / 47.7%` | `3.9% / 12.5%` | `31.6%` (`13.8%` / `34.9%`) |
| `100` | `26.21M` | `2.14 / 1.83` | `1.84 / 1.86` | `3.64 / 3.15` | `6.36 / 5.73` | `7.92 / 7.69` | `7.99 / 7.99` | `30.9% / 66.0%` | `9.8% / 21.5%` | `31.6%` (`23.8%` / `32.9%`) |
| `125` | `32.77M` | `1.99 / 1.66` | `1.96 / 1.60` | `3.12 / 2.81` | `5.56 / 5.25` | `7.71 / 7.74` | `7.98 / 8.00` | `43.0% / 71.1%` | `17.6% / 31.6%` | `32.9%` (`28.7%` / `34.2%`) |
| `150` | `39.32M` | `1.75 / 1.62` | `1.62 / 1.55` | `3.05 / 2.60` | `5.45 / 5.18` | `7.75 / 7.68` | `7.97 / 7.98` | `44.5% / 74.6%` | `19.9% / 33.2%` | `33.9%` (`32.5%` / `34.2%`) |
| `175` | `45.88M` | `1.67 / 1.57` | `1.53 / 1.47` | `2.93 / 2.49` | `5.16 / 5.24` | `7.60 / 7.49` | `7.97 / 7.98` | `43.8% / 75.8%` | `23.4% / 38.7%` | `32.0%` (`30.0%` / `32.2%`) |
| **`200`** | **`52.43M`** | **`1.54 / 1.45`** | **`1.44 / 1.36`** | **`2.59 / 2.41`** | **`5.01 / 4.62`** | **`7.55 / 7.60`** | **`7.98 / 7.98`** | **`50.4% / 82.8%`** | **`24.6% / 38.3%`** | **`33.3%` (`28.7%` / `34.2%`)** |

- **Key Takeaways**:
  1. At `step 200` (`52.4M` decisions), `T0 = 1.54 / 1.45` (`Top4 = 98.0% / 99.6%`, `Top1 = 60.2% / 68.8%`) beats 37.0.2 `paper18m_stage1` (`80.4M` decisions, `T0 = 1.77`, `Top4 = 96.5%`) with 35% fewer samples.
  2. Turn diagnostics at iter 200 show tight low-tier economy (`Turn 12 stats = 742.6`, `unspent_gold = 0.44`) but low Tavern Tier (`Turn 10 tier = 2.16`, `Turn 12 tier = 2.36`), explaining `T4 = 7.55` / `T5 = 7.98` and confirming why S3-M2 A/B + S3-M3b (`Rust LibrarySpec` + `first-place goal`) are needed next.
  3. `slim_step_00000200.pt` sits right at the center of the `50% T2 + 50% T3` placement distribution (`avg ~3.8`, `Top1 ~37%`, `Top4 ~60%`), providing ideal signal for the 24-iter S3-M2 A/B and the ~7h (`1,100`-iter / `288.4M`-decision) S3-M3b main run.

### 9.5 S3-M2 24-Iter First-Place Reward A/B Acceptance (`s3_m2_ab24_linear` vs `s3_m2_ab24_firstplace`, `main@0fd03b4`, 2026-12-08)
- **Strict single-variable setup (`results/s3_m2_ab24/s3_m2_ab24_summary.json`)**:
  - Both arms initialized from `s3_m3a_warmup_paper18m slim_step_00000200.pt` (`sha256=c8954fbdf1...`), `4 × RTX 4090`, `TF32 · 256×256 · micro_batch=2048`, `50% T2 + 50% T3` Rust `LibrarySpec`, `24` iters = `6,291,456` decisions/arm (`~10 min` each).
  - `run_manifest.json` diff verified bit-identical except `created_at` and `placement_reward` (`linear` vs `first_place_mild` annealed `0 → 1.5M` decisions, leaving 18 full iters at `alpha = 1.0`).
  - **Training stability & parity**:
    - `s3_m2_ab24_linear`: `599.5s`, `10,631 dec/s`, `avg_place 4.027 → 3.349` (`it1-6 → it19-24`), `Top1 40.8%`, `Top4 68.1%`, `EV = 0.725`, `entropy = 1.268`, `grad_norm = 0.171`, `max_first_mb_ratio_err = 9.54e-6`, `0` NaN, `0` KL aborts, `0` Rust library errors.
    - `s3_m2_ab24_firstplace`: `588.3s`, `10,749 dec/s`, `avg_place 4.034 → 3.325`, `Top1 41.2%`, `Top4 68.8%`, `EV = 0.782` (**`+0.057`**), `entropy = 1.228`, `grad_norm = 0.157`, `max_first_mb_ratio_err = 1.05e-5`, `0` NaN, `0` KL aborts, `0` Rust library errors.
    - **Note on `v_vs_aux_reward_mae` (`0.303` linear / `0.361` firstplace)**: In `fixed_step` (`256 steps/iter`), `aux_head` trains only on `has_placement=True` segments (shorter episodes finishing inside the 256-step window), whereas `V(s)` bootstraps long winning episodes too; thus both `linear` and `firstplace` share a ~`+0.30` baseline offset (`+0.298` vs `+0.350`), confirming no value-head divergence under `first_place_mild`.
- **Frozen 37.2 Paired Evaluation (`SEEDSET_ACCEPT`, `n = 256` identical seeds/cell × 12 cells = `3,072` games/arm + `288` R2 tasks; `truncated = 0`, `rust_lib_errors = 0`, `dropped_trinkets = 0`, `dropped_secrets = 0`, `r2_fallback = 0`; eval config diff = `ckpt_sha256` only)**:

| Cell (`n = 256`) | Parent (`S3-M3a s200`) | Linear (`s24`) | **`FirstPlace` (`s24`)** | `FP − Lin` Place `[95% CI]` | `FP − Lin` Top1 `[95% CI]` (`p`) | `FP − Lin` Top4 `[95% CI]` |
|---|---:|---:|---:|---:|---:|---:|
| `T0 sample` | `1.54 (60.2/98.0%)` | `1.65 (60.5/98.8%)` | **`1.49 (65.2/98.4%)`** | **`-0.160 [-0.301, -0.023]*`** | `+4.7% [-2.7, +12.1]` (`0.251`) | `-0.4% [-2.3, +1.6]` |
| `T0 greedy` | `1.45 (68.8/99.6%)` | `1.39 (71.1/99.2%)` | `1.41 (69.9/98.8%)` | `+0.016 [-0.105, +0.141]` | `-1.2% [-8.2, +5.9]` (`0.830`) | `-0.4% [-2.3, +1.2]` |
| `T1 sample` | `1.44 (75.8/97.7%)` | `1.43 (73.4/97.7%)` | `1.45 (73.8/97.7%)` | `+0.020 [-0.113, +0.152]` | `+0.4% [-5.9, +6.6]` (`1.000`) | `+0.0% [-2.3, +2.3]` |
| `T1 greedy` | `1.36 (80.1/98.8%)` | `1.30 (78.9/98.8%)` | **`1.27 (83.2/98.8%)`** | `-0.035 [-0.148, +0.082]` | `+4.3% [-1.6, +10.2]` (`0.185`) | `+0.0% [-2.0, +2.0]` |
| `T2 sample` | `2.59 (50.4/82.8%)` | `2.41 (48.0/85.9%)` | **`2.33 (55.1/85.2%)`** | `-0.074 [-0.348, +0.207]` | **`+7.0% [+0.4, +13.7]*`** (`0.050`) | `-0.8% [-6.2, +4.7]` |
| `T2 greedy` | `2.41 (52.0/82.8%)` | `2.04 (57.0/90.6%)` | **`1.91 (62.5/91.0%)`** | `-0.133 [-0.367, +0.105]` | `+5.5% [-0.8, +11.7]` (`0.109`) | `+0.4% [-3.9, +4.7]` |
| `T3 sample` | `5.01 (24.6/38.3%)` | `4.98 (24.2/43.0%)` | `5.00 (25.0/41.4%)` | `+0.012 [-0.406, +0.434]` | `+0.8% [-5.5, +7.0]` (`0.901`) | `-1.6% [-9.0, +5.9]` |
| **`T3 greedy`** | `4.62 (27.3/49.6%)` | `4.72 (25.8/44.9%)` | **`4.30 (36.3/49.2%)`** | **`-0.414 [-0.789, -0.035]*`** | **`+10.5% [+4.7, +16.4]*`** (`0.001`) | `+4.3% [-2.7, +11.3]` |
| `T4 sample` | `7.55 (3.5/5.1%)` | `7.49 (4.3/5.9%)` | `7.52 (2.3/5.1%)` | `+0.023 [-0.230, +0.277]` | `-2.0% [-5.1, +1.2]` (`0.332`) | `-0.8% [-5.1, +3.1]` |
| **`T4 greedy`** | `7.60 (1.6/4.7%)` | `7.61 (0.8/3.9%)` | **`7.41 (4.7/7.4%)`** | `-0.195 [-0.449, +0.043]` | **`+3.9% [+1.2, +7.0]*`** (`0.013`) | `+3.5% [-0.4, +7.4]` |
| `T5 greedy` | `7.98 (0.0/0.0%)` | `7.95 (0.0/0.8%)` | `7.91 (0.8/1.2%)` | `-0.035 [-0.141, +0.059]` | `+0.8% [+0.0, +2.0]` (`0.500`) | `+0.4% [-1.2, +2.0]` |
| **Pooled `T2+T3+T4 greedy` (`n=768`)** | `4.878` | `4.789` | **`4.542`** | **`-0.247 [-0.417, -0.077]*`** | **`+6.64% [+3.65, +9.64]*`** (`<0.0001`) | `+2.73% [-0.39, +5.86]` |
| **Pooled `T2+T3+T4 sample` (`n=768`)** | `5.052` | `4.961` | `4.948` | `-0.013 [-0.204, +0.175]` | `+1.95% [-1.30, +5.21]` (`0.264`) | `-1.04% [-4.43, +2.34]` |
| `R2` (288 tasks) | `33.34%` (`28.8/34.2`) | `29.81%` (`27.5/30.3`) | `30.73%` (`26.3/31.6`) | — | McNemar `+16 / -15` (`p = 1.000`) | — |

- **Mechanistic Diagnostics & Decision**:
  1. **Placement-distribution shift verified**: On `T3 greedy` (`1st..8th`), `parent = [70, 29, 11, 17, 10, 16, 15, 88]`; `linear` pushed 8th places (`88 → 70`) into 5th–7th (`41 → 71`) while losing 1st–2nd (`99 → 84`); `firstplace` cut 8th places identically (`88 → 69`) while lifting 1st places to **`93` (`+27` wins over `linear`)**.
  2. **Source of short-horizon gain (honest caveat)**: Over 24 short iters (only 18 full iters at `alpha = 1.0`), Turn 12 Tavern Tier remained low (`T3 greedy`: `firstplace 2.27` vs `linear 2.37`; `T4 greedy`: `2.22` vs `2.43`). The immediate gain came from sharper late-game board building and tighter gold use (`T3 greedy` T12 stats `904 vs 848`, T14 `1,681 vs 1,537`; `T4 greedy` T12 stats `1,073 vs 870`, survival `23 vs 14`). Breaking into Tier 5–6 late-game scaling requires the full **9h S3-M3b (`1,300` iters / `340.8M` decisions)** scale.
  3. **Verdict**: **Lock `first_place_mild`** and upgrade `configs/ppo_stage3_main_paper18m.yaml` to the **9h Phase 1 production preset** (`1,300` iters = `340.8M` decisions, `lr_decay_start_iter=900`, `placement_reward` ramp `10M → 25M`, `keep_slim=28`), launching **S3-M3b (`s3_m3b_main_paper18m`)** on top of `PR #49` (`92ee3a9`) initialized from `s3_m3a_warmup_paper18m slim_step_00000200.pt`.

### 9.6 S3-M3b 9h Phase 1 Main Run (`s3_m3b_main_paper18m`, `main@213b483`, 2026-12-09) & Tier-1 Root-Cause Audit
- **Setup & Health (`results/s3_m3b/s3_m3b_summary.json`)**:
  - `4 × RTX 4090`, `preset="37.2"`, real `card_text_emb_37_2.npy` (`4,287/4,287`), `TF32 · 256×256 · micro_batch=2048`, `1v7` Rust `LibrarySpec` (`25% T1.5 + 50% T2.5 + 25% T3.25`), `first_place_mild` (`10M → 25M` ramp), initialized from `s3_m3a_warmup_paper18m slim_step_00000200.pt`.
  - **Completed 1,300 iters = `340,787,200` decisions** in **`33,515.3s` (`9.31h`)** — first full Paper-scale single-stage run (> 310M decisions):
    - `iter_s`: median **`21.00s`**, mean `25.78s`, p95 `48.31s`, max `51.70s`; steady median throughput **`12,483.3 dec/s`**.
    - **Health**: `max_first_mb_ratio_err = 2.48e-5 < 1e-4`, `0` NaN iters, `0` KL aborts, `0` Rust library errors, `0` dropped trinkets/secrets.
    - **PR #49 Straggler Diagnosis**: All **`115/115` (100.0%)** slow iterations (`> 45s`) were caused by single-rank `t_batch_pack > 15s` (`rank 1: 115`, `rank 2: 1`, `rank 0/3: 0`), wasting ~55 min total; `batch_pack_obs` / `batch_pack_1d` sub-timers added in Phase 2 to isolate large-array allocation vs 1D concat.
- **Training Trajectory**: `avg_placement` `6.693 (it1) → 2.783 (it100) → 2.406 (it400) → 2.035 (it800) → 1.872 (it1300)` (`Top1 2.7% → 70.5%`, `Top4 12.0% → 90.0%`, `EV 0.797 (it100) → 0.701 (it1300)`, `entropy 1.170 → 0.625 (it800) → 0.730 (it1300)`), while `Upgr%` dropped `0.62% → 0.25% (it600) → 0.47%` and `T10/T12 tier` fell `2.26/2.77 (it1) → 1.13/1.55 (it600) → 1.40/1.94 (it1300)` even as `T12 stats` climbed to `1,200`.
- **Frozen 37.2 Plan B Eval Progression (`SEEDSET_ACCEPT`, `n = 256`/cell, `0` truncated, `0` Rust errors)**:

| Step | Decisions | `T0` (s / g) | `T1` (s / g) | `T2` (s / g) | `T3` (s / g) | `T4` (s / g) | `T5` (s / g) | `T3` Top1/Top4 (s\|g) | `T4` Top1/Top4 (s\|g) | `R2` Dec (`PM`/`VR`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `start (M3a s200)` | `0` | `1.54 / 1.45` | `1.44 / 1.36` | `2.59 / 2.41` | `5.01 / 4.62` | `7.55 / 7.60` | `7.98 / 7.98` | `24.6/38.3` \| `27.3/49.6` | `3.5/5.1` \| `1.6/4.7` | `33.3%` (`28.8`/`34.2`) |
| `200` | `52.4M` | `1.31 / —` | `—` | `1.93 / —` | `4.23 / —` | `7.26 / —` | `—` | `35.2/51.6` \| `—` | `5.9/9.8` \| `—` | `—` |
| `400` | `104.9M` | `1.34 / —` | `—` | `1.79 / —` | `4.00 / —` | `7.10 / —` | `—` | `37.1/57.0` \| `—` | `6.2/11.3` \| `—` | `—` |
| `600` | `157.3M` | `1.26 / —` | `—` | `1.61 / —` | `3.43 / —` | `6.81 / —` | `—` | `46.5/66.4` \| `—` | `10.9/16.0` \| `—` | `—` |
| `800` | `209.7M` | `1.21 / —` | `—` | `1.70 / —` | `3.39 / —` | `6.90 / —` | `—` | `44.1/67.2` \| `—` | `8.6/16.0` \| `—` | `—` |
| `1000` | `262.1M` | `1.21 / —` | `—` | `1.59 / —` | `3.23 / —` | `6.55 / —` | `—` | `48.0/69.1` \| `—` | `14.1/19.5` \| `—` | `—` |
| `1200` | `314.6M` | `1.16 / —` | `—` | `1.37 / —` | `3.24 / —` | `6.73 / —` | `—` | `48.0/69.5` \| `—` | `10.9/17.2` \| `—` | `—` |
| **`1300`** | **`340.8M`** | **`1.18 / 1.16`** | **`1.08 / 1.08`** | **`1.37 / 1.43`** | **`3.21 / 2.91`** | **`6.63 / 6.53`** | **`7.84 / 7.86`** | **`53.9/68.4` \| `57.8/73.0`** | **`12.9/18.4` \| `13.7/19.5`** | `25.1%` (`22.5`/`25.0`) |

- **Root-Cause Findings & Cross-Model Synthesis (`docs/audits/2026-12-09_cross_model_s3_m3b_tier1.md`)**:
  1. **Zero Simulator Bug — Emergent Patch 37.2 Timewarp Tier-1 Strategy**: Turn 6 Minor Timewarp & Turn 9 Major Timewarp supply tier-independent scaling engines strong enough to hit `~1,961` Turn 14 stats on `T3 greedy` (`57.8%` Top-1, `T0 = 1.16`, `T1 = 1.08`, `T2 = 1.37`) without leveling past Tier 1–2. Because training `rung_mix` capped at `T3.25`, Tier-1 camping hit `~71%` Top-1 and collapsed `p(Upgrade)` to `0.02%` median (`23/3,507 = 0.66%` chosen).
  2. **Why Native Uniform T4/T5 Fails Early & Piecewise Steepened Curves Win**: On `T4 greedy`, `146/177 (82.5%)` of 8th-place finishes died **before Turn 9** (alive count drops `255 (T7) → 224 (T8) → 110 (T9)`). Raising Turns 1–7 uniformly to T4/T5 punishes early leveling even harder. Cross-model double-blind review with Codex (`gpt-6.2-astra`) locked **50% piecewise steepened curves** (`T1.75→T4.0` and `T2.25→T4.5` ramping smoothly Turns 8–13) + `25%` anchor (`T2.0/T3.25`) + `25%` native high (`T3.5/T4.0/T4.5`), paired with an **empty-shop `Freeze` guard** in `ActionFilter` (fixing verified 9× no-op Freeze loops on empty shops).
  3. **Next**: Run **100-iter Phase 2 Gate (`configs/ppo_stage3_phase2_gate100.yaml`)** from `s3_m3b_main_paper18m slim_step_00001300.pt`, verify Tavern Tier & `Upgr%` lift and `T4 < 6.53`, then launch **9h Phase 2 Main (`configs/ppo_stage3_phase2_main_paper18m.yaml`, 1,250 iters / 327.7M decisions)**.

### 9.7 Stage 3 Phase 2 Dual-Arm 100-Iter Gate (`s3_phase2_gate100_from1000` vs `from1300`, `main@d2e5aea`, 2026-12-09) & Phase 2B Breakout Pivot
- **Setup & Health (`results/s3_phase2_gate100/s3_phase2_gate100_summary.json`)**:
  - Identical `configs/ppo_stage3_phase2_gate100.yaml` (`50%` piecewise `T1.75→T4.0` / `T2.25→T4.5 @T8-13` + `25%` native `T3.5/T4.0/T4.5` + `25%` anchor `T2.0/T3.25`, empty-shop `Freeze` guard, `first_place_mild alpha=1.0`, `lr=1e-4`), `100` iters = `26.2M` decisions/arm (`Arm A`: `38.5 min`, `med 21.16s`; `Arm B`: `34.6 min`, `med 20.39s`, `0` slow iters; both `0` NaN, `0` KL aborts, `0` Rust errors).
  - **Straggler Root Cause Proven (`100%`)**: In `Arm A`'s 6 slow iters (`35–48s`), `t_batch_pack_obs` peaked at **`28.21s`** while `t_batch_pack_1d` was **`0.015s`** — confirming per-iter ~750 MB Linux kernel allocation/page-fault stalls (fixed in Phase 2B via double-buffered pre-allocation in `FixedStepRolloutCollector`).
- **4-Way Frozen 37.2 Paired Eval (`SEEDSET_ACCEPT`, `n = 256`/cell)**:

| Model | `T0` (s/g) | `T2` (s/g) | `T3` (s/g) | `T4` (s/g) | `R2` (`PM`/`VR`) | `T3\|T4` T12 Tier | `T3\|T4` T14 Stats |
|---|---:|---:|---:|---:|---:|---:|---:|
| `M3b s1000` | `1.21 / 1.21` | `1.59 / 1.45` | `3.23 / 3.32` | `6.55 / 6.67` | `30.2%` (`32.5`/`29.6`) | `1.75 \| 1.78` | `1,761 \| 2,346` |
| `M3b s1300` | `1.18 / 1.16` | `1.37 / 1.43` | `3.21 / 2.91` | `6.63 / 6.53` | `25.1%` (`22.5`/`25.0`) | `1.61 \| 1.66` | `1,961 \| 2,335` |
| **`Arm A (from1000)`** | `1.20 / 1.21` | `1.57 / 1.52` | **`2.93`** (`p=0.033*`) / `3.20` | `6.55` / **`6.39`** | **`30.8%` (`37.5`/`28.9`)** | **`1.37 \| 1.48`** | `1,853 \| 2,588` |
| **`Arm B (from1300)`** | `1.23 / 1.22` | `1.41 / 1.38` | `2.95` / **`2.79`** (`59.8%` T1) | `6.92` / `6.59` | `25.4%` (`17.5`/`26.3`) | **`1.42 \| 1.35`** | `2,259 \| 3,139` |

- **Gate Verdict & Breakout Diagnosis (`docs/audits/2026-12-09_cross_model_p2_breakout.md`)**:
  - **DO NOT launch 9h main on `gate100` config**: Both arms lowered T12 Tavern Tier further (`1.75 → 1.37`, `1.61 → 1.42`) while pushing Tier-1 Timewarp T14 stats to `2,588–3,139` — which **exceeds** bot-relative `T4` (`1,806`) and `T5` (`2,708`), yielding `60%–73%` T4 Top-1 among Turn 12 survivors without leveling! Meanwhile, real 37.2 human Turn 15 medians are `7,171–8,816` (~3× Tier-1 Timewarp's ceiling).
  - **Phase 2B Breakout Plan (2-Step 100-Iter Gates before 9h Main)**:
    1. **Gate 1 (`configs/ppo_stage3_phase2b_gate1.yaml`)**: Start from **`S3-M3a step 200`** (`entropy=1.38`, `T8=1.97`, `T14=2.94`, not yet locked into Tier-1), train 100 iters against **`50%` human-calibrated Curve A (`T1–6 1.0× → T8 1.75× → T10 5.25× → T15 11.5×`) + `25%` Curve B (`T1–6 1.5× → T15 10.5×`) + `25%` unscaled `1.0×` Arm B snapshot library**; verify Tier 4–6 shop-minion deployment & paired win over `M3a s200` and `Arm B` via `scripts/eval_gate_breakout.py`.
    2. **Gate 2 (`configs/ppo_stage3_phase2b_gate2_pressure.yaml`)**: Continue 100 iters from Gate 1 s100 adding `15%` native `T4.0` + `10%` native `T5.0` pressure, requiring frozen `T4 sample` beat `Arm A` by `>= 0.25` and `T5 greedy` Turn 9 survival lift `20/256 → 40+/256` before launching 9h main.

### 9.8 Stage 3 Phase 2B Gate 1 & Gate 2 Verified Results (`main@fbe7bd9`, 2026-12-09) → 9h Main Recipe Locked
- **Engineering Verification (Double-Buffered Obs Packing)**:
  - `s3_phase2b_gate1` (`35.0 min`, `med 20.65s`, `max 25.42s`, `0` slow iters `>30s`) & `s3_phase2b_gate2` (`34.4 min`, `med 20.34s`, `max 23.92s`, `0` slow iters `>30s`): `t_batch_pack_obs` dropped from `28.21s` peak down to **`0.099s–0.103s` median** (`270×` reduction, `0` Rust errors, `0` drops, `ratio_err <= 1.24e-5`).
- **Gate 1 (`s3_phase2b_gate1`, 100 iters from `M3a s200`, `50%` Curve A + `25%` Curve B + `25%` Arm B `1.0×` snapshot) — PASS (Historic High-Tier Breakout)**:
  - Training `Upgr%` climbed monotonically **`0.60% → 0.85%–0.90%`** (first run ever to reverse Tier-1 collapse), `EV = 0.779`, `norm_entropy = 0.309`.
  - Paired breakout eval (`eval_gate_breakout.py`, `n=256`, `sample`, `seed_base=5500000`):
    - **`steep_curve_A` (`T6=67, T10=1088, T12=2597, T15=7388`)**: `Gate1` beat `M3a` significantly (`5.68 → 5.40`, `-0.281 [-0.512, -0.047]*`), `T4<=12` jumped **`17 → 55` (`3.2×`, vs `Arm B = 0`)**, verified non-Timewarp Tier 4–6 shop minions `n_tier4_shop_active` jumped **`11 → 39` (`3.5×`, vs `Arm B = 0`)** with **`22/39 (56.4%)` Top-4**, and T14 Tavern Tier broke **4.18** (`Arm B` capped at `3.5%` Top-1 on `steep_curve_A`).
    - **`snapshot_dev` (`1.0×` Arm B)**: `Gate1` gained **`-0.848 [-1.207, -0.492]*`** (`5.20 → 4.35`, Top-1 `18.0% → 24.6%`), and games fielding Tier 4–6 shop minions by T12 achieved **`24/30 (80.0%)` Top-4** against Arm B!
  - Frozen R1-37.2 + R2: every cell improved over `M3a s200` (`T0 1.38/1.41`, `T2 2.26/2.08`, `T3 4.37/4.20`, `T4 7.35/7.36`, `R2 32.24% / PM 31.25%`) while lifting T12/T14 tier across all tiers (`T3 sample T12=3.03 / T14=3.83`).
- **Gate 2 (`s3_phase2b_gate2`, 100 iters from `Gate1 s100`, adding `15%` native `T4` + `10%` native `T5`) — FAIL (Native T4/T5 Early Pressure Rejected)**:
  - Adding native `T4/T5` spiked `T6 p90` from `123 → 263` while diluting `T15 p50` `6,638 → 4,793`.
  - Result: `T5 greedy` Turn 9 survival stayed stuck at `20/256` (`T5 = 7.95 / 7.88`), `T4 sample` **regressed** `7.35 → 7.48` (`Top-1 6.2% → 3.5%`), **`R2 Policy-Map` crashed `-10%` (`31.25% → 21.25%`, total `32.24% → 28.89%`)**, training `Upgr%` slid back `0.86% → 0.65%`, and T12/T14 Tavern Tier dropped `-0.35` to `-0.79` across every exam cell (`T3 greedy T14 stats 2,127 → 1,713`).
- **Decision (Locked 9h Formal Main Run)**:
  - Reject Gate 2; launch **`s3_phase2b_main_paper18m`** (`configs/ppo_stage3_phase2b_main_paper18m.yaml`, **`1,400` iters / `367.0M` decisions / ~8.0h**) initialized from **`Gate1 s100`** using the pure verified **Gate 1 breakout mix (`50%` Curve A + `25%` Curve B + `25%` Arm B `1.0×` snapshot, `0%` native T4/T5)**, cosine LR decay `1.0e-4 → 3.0e-5` from iter 800, slim checkpoints every 200 iters, and automatic VPS diagnose push in `eval_gate_breakout.py`.

### 9.9 Stage 3 Phase 2B 1,400-Iter Formal Main Run (`s3_phase2b_main_paper18m`, `main@a0283d5`, 2026-12-10) → Phase 2C Route A Dual-Arm A/B
- **Training Telemetry (`367.0M` decisions, `8.73h` wall, `med=20.29s`, `mean=22.45s`, `97` host-contention iters `>35s`, `t_batch_pack_obs med=0.098s / max=1.20s`)**:
  - `0` Rust library errors, `0` dropped trinkets/secrets, `0` NaN, `0` KL aborts, `first_mb_ratio_max_err <= 1.53e-5`, `100%` successor bootstrap (`0` zero / `0` last_value).
  - Trajectory (`it 1 → 600 → 1000 → 1400`): train `avg_placement` `6.62 → 3.93 → 3.63 → 3.56`, `top1` `0% → 21.0% → 23.0% → 26.5%`, `top4` `6.4% → 58.1% → 65.0% → 66.1%`, `EV` `0.725 → 0.848 → 0.838 → 0.856`, `norm_entropy` `0.287 → 0.151 → 0.112 → 0.111` (mainly `move` conditional entropy `2.148 → 0.186`; `buy`/`play_mag` stable; `type_entropy` `0.350 → 0.171`).
  - Two anomalies diagnosed: `iter 99` (`pl=6.72, games=231`) = benign `--resume` boundary after `iter 98`; `iter 929–955` = real PPO KL shock (`it 929 gnorm=0.457` → `it 930 approx_kl=0.0245 / post_kl=0.0471`, missed by `0.15` breaker → 25-iter EV/Top-1 dip & temporary `step 1000` R2 drop to `22.3%`, fully recovered by `step 1200–1400`).
- **Paired Breakout Eval (`diagnose/phase2b_main_breakout_eval.json`, auto-uploaded to VPS, `n=256, sample`)**:
  - **`steep_curve_A` (`T15=7,388`)**: **`Main_s1400 = 3.88` (`20.3%` Top-1, `55.9%` Top-4, `T14 p50=3,651`)** decisively beats `ArmB_s100 = 4.38` (`3.5%` Top-1, **`-0.508 [-0.781, -0.238]*`**) and `Gate1_s100 = 5.40` (`-1.523*`).
  - **`snapshot_dev` (`1.0×` Arm B)**: **`Main_s1400 = 2.83` (`52.7%` Top-1, `73.8%` Top-4)** crushes `ArmB_s100 = 3.51` (`39.8%` Top-1, **`-0.684 [-1.047, -0.313]*`**) and still improved `-0.520 [-0.859, -0.184]*` from `Main_s1000` (`3.35 → 2.83`).
- **Frozen R1-37.2 + R2 Full 13/13 Eval (`step 1400`)**:
  - `T0 = 1.18/1.17`, `T2 = 1.43/1.42`, `T3 = 3.31/3.15` (`57.0%` Top-1), `T4 = 6.86/6.69` (`39/49 = 79.6%` Top-1 among Turn-12 survivors, but `219 → 85` Turn 8→9 wipeout!), `T5 = 7.91/7.93` (`140 → 9` Turn 8→9 wipeout), **`R2 = 31.3% (Policy-Map 33.8% / 27/80)`**.
- **Cross-Model Diagnosis & Phase 2C Route A Decision (`docs/audits/2026-12-10_cross_model_p2b_main.md`)**:
  - Frozen `T4/T5` losses stem from Turn 6–9 early tempo (`Main_s1400` T6/T8 = `105/208` vs `Curve A` soft `T6=67` vs `T4` `223/378`), while `T4<=12` declined `55 → 11` as Tier 2–3 Timewarp (`T14=3,651`) sufficed under soft early turns.
  - **Next (Route A, matched 350-iter A/B from `Main_s1400` → `--resume` winner to 800 iters)**:
    - `ab350_ctrl` (`configs/ppo_stage3_phase2c_ab350_ctrl.yaml`): exact Phase 2B mix, `lr=6.0e-5`, tightened KL breaker `0.015 × 2.0 = 0.030`.
    - `ab350_tempo` (`configs/ppo_stage3_phase2c_ab350_tempo.yaml`): identical seed/LR/batch/KL breaker, carving `15%` from Curve A into gentle Turn 6–9 transition **Curve C (`T1-4 1.0× → T6 1.75× [~115] → T8 2.50× [~280] → T10 5.25× → T15 11.5×`)** + **Gen-2 mixed snapshot pool (`ArmB_s100 + Main_s1400`)**.
    - Winning arm seamlessly extends 350 → 800 iters via `--resume` (`configs/ppo_stage3_phase2c_ext800_{ctrl,tempo}.yaml`, cosine decay from iter 500 to `2.5e-5`).









