# Codex Cross-Model Red-Team Audit — Stage 2C Adaptive Library Dashboard (`agy/stage2c-dashboard-ui`)

- **Date**: 2026-12-06
- **Author**: Antigravity (Gemini)
- **Auditor**: OpenAI `codex-cli 0.172.0` (`gpt-6.2-astra`, `-s read-only --ephemeral`)
- **Scope**: `src/autotavern_rl/dashboard.py`, `scripts/dashboard_receiver.py`, `tests/test_stage2c_dashboard.py`.

## Findings & Resolutions (0 P0, 1 P1, 4 P2)

| # | Severity | Summary | Resolution |
|---|---|---|---|
| 1 | **P1** | Stale VPS metrics could overwrite a fresher embedded Stage 2C panel (including an existing panel missing `data-stage2c-iter`). | Fixed (R1 + R2 closure): emit `data-stage2c-iter="<iter>"` on rendered sections and preserve any existing panel when `embedded_iter is None or latest_iter <= embedded_iter`; regression tests cover stale iter=1, unversioned existing section, and newer iter=3 refresh. |
| 2 | **P2** | `recent_events` grew unboundedly during loop before slicing. | Fixed: cap `recent_events` in-loop to last 6 entries. |
| 3 | **P2** | Single-quoted `id='stage2c-library-section'` detection. | Fixed: detect both single and double quotes to prevent duplicate insertion. |
| 4 | **P2** | Out-of-range `scale_rate` could format as `inf%`; string `"false"` evaluated truthy for `changed`. | Fixed: require `0.0 <= scale_rate <= 1.0`, `t_library_inject >= 0.0`, and `ev.get("changed") is True`; regression tests added. |
| 5 | **P2** | Unbounded free-text in `library_streak_dir`. | Fixed: strict enum allowlist `("up", "down", "hold")`; regression test added. |

## Verification
- Full `pytest -v`: **357 passed, 0 failed, 0 skipped**.
- Privacy/hygiene scan across changed files: **0 hits**.
