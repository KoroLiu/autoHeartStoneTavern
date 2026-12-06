# Codex Cross-Model Red-Team Audit — Stage 2C Adaptive Calibrated Library (`agy/stage2c-adaptive-library`)

- **Date**: 2026-12-06
- **Author**: Antigravity (Gemini)
- **Auditor**: OpenAI `codex-cli 0.172.0` (`gpt-6.2-astra`, `-s read-only --ephemeral`)
- **Scope**: `opponent_library.py`, `opponent_pool.py`, `episode_buffer.py`, `ppo_train.py`, `provenance.py`, `lab_guard.py`, `scripts/build_stage2c_library.py`, `scripts/profile_iter.py`, `configs/ppo_stage2c_run1_paper18m.yaml`, `docs/runbooks/stage2c-node01.md`, `tests/test_stage2c_adaptive_library.py`.

## Round 1 Findings (2 P0, 9 P1, 4 P2 — Verdict: `FIX-FIRST`)

| # | Severity | Area | Finding Summary | Resolution |
|---|---|---|---|---|
| 1 | **P0** | `scripts/build_stage2c_library.py` | Default curve calibration (without `--reference-curves`) used `bot_entries` before `split_train_exam`, allowing exam-split entries to influence training T1..T4 curves. | Fixed: filter `train_entries` by `source_kind == "engine_bot"` and pass `[train_path]` only; added regression test. |
| 2 | **P0** | `ppo_train.py` `_validate_training_library_meta` | Policy/mixed training libraries could omit `source_ckpts`/`source_ckpt_sha256` (or claim `source="engine_bots"` while containing policy entries or unhashed ckpts) and bypass `HELD_OUT_SHA256` checks. | Fixed (R1 + R2 closure): non-pure-bot OR any library listing `source_ckpts` requires a complete `source_ckpt_sha256` dict of 64-hex digests checked against `HELD_OUT` & `HELD_OUT_SHA256 \| blocked_sha256`; pure-bot declarations also scan entries' `source_kind` to reject non-bot entries; added regression tests. |
| 3 | **P1** | `opponent_library.py` `AdaptiveLibraryDifficulty.record_tables` | Single rollout batch with multiple easy/hard windows could skip across an untested rung or spill leftover old-rung tables into the new rung's first window. | Fixed: pass `rung_used`, ignore mismatched-rung batches, and clear `window_buffer` + `break` immediately on any `changed=True`; added regression test. |
| 4 | **P1** | `opponent_library.py` `collect_policy_entries` | `EndTurn` snapshots were committed before `env.step`, risking stale snapshots if `EndTurn` was rejected. | Fixed: stage `pending_snapshots` before `env.step` and commit only seats where `not rejected[si]` after `env.step`. |
| 5 | **P1** | `opponent_library.py` `collect_policy_entries` | All-zero mask or consecutive-rejection fuse marked `game_done` silently, allowing truncated trajectories to be published. | Fixed: immediately raise `RuntimeError` with `(game, seed, turn, slot)` on any fuse trigger. |
| 6 | **P1** | `opponent_library.py` `_pick` | Two-pointer binary search visited duplicate `board_stats` on the left in reverse index order, breaking R1-v0 stable-argsort parity. | Fixed via `LibraryTurnIndex` grouping identical `log(board_stats)` into ascending-index runs and merging equidistant runs in ascending original index order; verified bit-identical to `np.argsort(..., kind="stable")[:k]` across duplicate stats. |
| 7 | **P1** | `opponent_library.py` `on_turn_start` | Partial `entry["stats"]` dicts skipped `reset_host_stats`, retaining stale host counters for omitted keys. | Fixed: per-key copy when present in `entry["stats"]`, otherwise reset missing keys to engine defaults when `reset_host_stats=True`; added partial-stats regression test. |
| 8 | **P1** | `ppo_train.py` `--resume` & `load_state_dict` | `--resume` could silently switch Stage 2B/2C library mode or rebuild missing/partial `library_difficulty_state` fields (`window_buffer`/`streak`). | Fixed (R1 + R2 closure): validate `resumed_ckpt_had_library == cur_has_library` before branching, require `library_sha256`, `curves_sha256`, and `library_difficulty_state`, and enforce `load_state_dict(..., strict=True)` requiring all core keys (`rung`, `window_buffer`, `streak_dir`, `streak_count`, `windows_completed`); added regression tests. |
| 9 | **P1** | `opponent_library.py` / `ppo_train.py` | Each game/wave rebuilt the entire library log-stat index (32× per wave per rank). | Fixed: immutable `LibraryTurnIndex` built once per rank and shared via `turn_index=`. |
| 10 | **P1** | `scripts/build_stage2c_library.py` | Duplicate policy checkpoint basenames from different runs silently overwrote `ckpt_sha_map[p.name]`. | Fixed: reject duplicate basenames with differing SHA-256 before collection; added regression test. |
| 11 | **P1** | `ppo_train.py` DDP `runner_waves` | Single scalar `runner_waves` could not restore per-rank wave counters if ranks differed before interrupt. | Fixed: gather & persist `runner_waves_by_rank` on every iter and stop-save path, restoring per-rank on `--resume`. |
| 12 | **P2** | `episode_buffer.py` | `ctl.tick` ran per active library seat rather than per game step. | Fixed: deduplicate via `ticked_games` so `tick` runs at most once per game per env step. |
| 13 | **P2** | `ppo_train.py` `_scheduled_lr` | Allowed `lr_decay_start_iter >= total_iterations`. | Fixed: enforce `lr_decay_start_iter < total_iterations` + regression test. |
| 14 | **P2** | `scripts/build_stage2c_library.py` / `ppo_train.py` | Basename fields (`library_name`, `source_ckpts`) preserve filename tokens. | Deferred to `docs/backlog.md` (consistent with repo-wide `provenance.py` basename + SHA-256 policy). |
| 15 | **P2** | `tests/test_stage2c_adaptive_library.py` | 2-rank DDP test did not assert non-zero rank rung sync on an actual rung transition. | Fixed: force `2.0 -> 2.25` rung transition after iter 1 and assert BOTH ranks observe `[2.0, 2.0, 2.25]` + `runner_waves_by_rank` length 2. |

## Round 2 Verification

- 13/15 items verified **FIXED** (12 fixed + P2 #14 logged in `docs/backlog.md`).
- 2 residual edge cases identified in Round 2 (P0 #2 pure-bot claim with listed unhashed ckpts or `source_kind="policy"` entries; P1 #8 partial `library_difficulty_state` missing `window_buffer`/`streak` keys) were immediately closed with strict validation and dedicated regression tests, followed by full repository `pytest -v` (zero failures, zero skips) and privacy hygiene scan (zero leaks).
