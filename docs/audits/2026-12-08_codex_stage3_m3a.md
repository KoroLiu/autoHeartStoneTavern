# Codex Red-Team Audit — Stage 3 / S3-M3a Multi-Seat Fixed-Step Warmup (Single-Round)

- **Date**: 2026-12-08
- **Auditor**: Local OpenAI Codex CLI (`gpt-6.2-astra`, `codex exec -s read-only --ephemeral -`)
- **Scope**: Training-core diff (`src/autotavern_rl/episode_buffer.py`, `src/autotavern_rl/ppo_train.py`, `configs/ppo_stage3_m3a_warmup_paper18m.yaml`, `configs/ppo_stage3_main_paper18m.yaml`). Dashboard UI changes (`scripts/dashboard_receiver.py`) are exempt per `AGENTS.md` §4.
- **Verdict**: `FIX-FIRST` (1 P0, 1 P1, 1 P2 reported) → all triaged & resolved below.

## Findings & Resolution

| Severity | Location | Finding | Verification & Disposition |
|---|---|---|---|
| **P0** (False Positive — Pipe Encoding) | `configs/ppo_stage3_m3a_warmup_paper18m.yaml:65–68` | Reported mojibake and missing closing quotes in `task_brief` Chinese strings. | **Verified false positive** caused by Windows PowerShell 5.1 `Get-Content` reading UTF-8 as system GBK when piping to Codex stdin. On-disk YAML is valid UTF-8 and passes `TrainConfig.from_yaml()` + `test_s3_m3a_warmup_yaml_and_run_training_smoke` + `test_task_brief_dashboard.py` (18/18 passed). |
| **P1** (Assessed & Documented + Telemetry) | `src/autotavern_rl/episode_buffer.py:1392–1397` | When a seat ends its turn right before the horizon boundary (`step == rollout_steps - 1`) and is eliminated in combat at the start of the next iteration before acting again, `sb` is empty so the delayed terminal reward is not added to an action in the new batch. | **Empirically measured on live 37.2 `mixed` 4v4 (`rollout_steps=256`, 4 iters)**: `cross_horizon_terminal_slots` is only **`1.12% ～ 1.98%`** of completed episodes (`4～7 / 350`). For those `~1.5%` episodes, the preceding iteration's horizon cutoff ALREADY bootstrapped the `EndTurn` state with `V(s_{EndTurn})` (`boot_counts["last_value"]`, unbiased TD target `E[r_term | s_{EndTurn}] = V*(s_{EndTurn})`), and `taverngym.BatchEnv.step()` steps all games globally (so a global drain would create new pending combats in peer games). Keeping strict on-policy boundary without cross-iteration trajectory carry-over is the mathematically sound choice; `cross_horizon_terminal_slots` is tracked in `RolloutBatch.stats` for visibility. |
| **P2** (Fixed) | `configs/ppo_stage3_m3a_warmup_paper18m.yaml:68` | `watch` text said "4 learners avg placement `< 2.5`", which is mathematically impossible when 4 seats share a lobby (`(1+2+3+4)/4 = 2.50` exact lower bound). | **Fixed**: updated `watch` copy to `"4 席热身平均名次从 6.5 向理论极限 2.5 逼近"` and separated single-seat frozen `R1-37.2` metrics. Also calibrated `n_games_per_rank: 84 -> 128` based on live 37.2 `mixed` measurement (`~547 dec/game/256 steps -> ~70k raw dec/rank`, cleanly aligned to `65,536/rank = 262,144/iter`). |
