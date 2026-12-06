# Codex Red-Team Audit — Occupied GPU Monitor Own-Card Selection & Live Refresh

- **Date**: 2026-12-06
- **Branch**: `agy/gpu-monitor-own-cards-fix`
- **Files audited**: `src/autotavern_rl/dashboard.py`, `scripts/dashboard_receiver.py`, `tests/test_gpu_dashboard.py`
- **Auditor**: local `codex exec -s read-only --ephemeral -` (`gpt-6.2-astra`)

## Summary

- **Round 1 Verdict**: `FIX-FIRST` (0 P0, 5 P1, 3 P2).
  1. **P1 #1 (Partial host telemetry bypass)**: Unconditional `observed <= world_size` branch could include a pure-foreign GPU when host sampling is partial. -> **Fixed**: removed unconditional count bypass; heuristic always requires `strict_own` (`max_foreign_pids == 0`) or `shared_own` (`has_own_active` with explicit `foreign_pids == 0` on at least one active sample); persistent overlap on an own card is handled via confirmed `allocated_gpu_ids`.
  2. **P1 #2 (Missing / non-finite / negative `foreign_pids` treated as 0)**: -> **Fixed**: `has_own_active` requires explicit finite `== 0.0` (both `foreign_pids` and `foreign_pids_max`), and explicitly present negative/NaN values set `has_invalid_foreign` to exclude the card from `strict_own` while preserving backward compatibility for legacy logs that omit the field entirely.
  3. **P1 #3 (`waiting_gpu` clearing priority)**: -> **Fixed**: `waiting_gpu` clears `allocated_gpu_ids = None` first (before parsing `status_reason` or inheriting previous `allocated_gpu_ids`) across `write_run_status`, `build_summary`, `_confirmed_gpu_ids_from_meta`, and `POST /upload`.
  4. **P1 #4 (Newer `status_reason` precedence over stale `allocated_gpu_ids`)**: -> **Fixed**: unified `_confirmed_gpu_ids_from_meta` and `write_run_status` migration always prefer `status_reason` GPU IDs over stale `allocated_gpu_ids`.
  5. **P1 #5 (Set-based refresh instead of count-only refresh)**: -> **Fixed**: `_inject_gpu_into_legacy_html` and `_render_index` compare GPU ID sets whenever confirmed allocation exists (handling equal-count swaps and shrinks + syncing `gpu_util_mean`), and verify `<section ...>` opening-tag ownership and non-duplicate `gpu-monitor-style`.
- **Round 2 Verification**:
  - Confirmed P1 #1 and P1 #4 resolved cleanly; flagged two subtle follow-ups on P1 #2 (all-negative/NaN card passing `strict_own` initial `0.0`) and P1 #3 (`write_run_status` resurrecting GPUs from prior `waiting_gpu` reason on subsequent `running` update), plus one transient race on P1 #5 (10s startup window when confirmed allocation moves to a new GPU before its first telemetry sample arrives).
  - **Applied immediately after Round 2**: added `has_invalid_foreign` guard in both `select_task_gpu_ids` implementations and `prev_is_waiting` guard in `write_run_status`, with regression tests for both. The 10s transient window before a newly allocated card appears in telemetry is intentional (cards with zero telemetry cannot render metrics) and resolves on the first 10s sample.
  - Per `AGENTS.md` §4 (2-round audit cap), no Round 3 was opened.
