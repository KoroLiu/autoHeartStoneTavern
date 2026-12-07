# Codex Red-Team Audit — Plain-Chinese Task Guide Cards (`agy/dashboard-plain-cards`)

- **Date**: 2026-12-06
- **Branch**: `agy/dashboard-plain-cards`
- **Files audited**: `src/autotavern_rl/dashboard.py`, `scripts/dashboard_receiver.py`, `src/autotavern_rl/lab_guard.py`, `src/autotavern_rl/ppo_train.py`, `configs/ppo_stage2c_run1_paper18m.yaml`, `tests/test_task_brief_dashboard.py`
- **Auditor**: local `codex exec -s read-only --ephemeral -` (`gpt-6.2-astra`)

## Summary

- **Round 1 Verdict**: `FIX-FIRST` (0 P0, 3 reported P1 — 1 PowerShell GBK piping false positive + 2 real P1, 1 P2).
  1. **P1 #1 (False positive — PowerShell pipe encoding)**: `tests/test_task_brief_dashboard.py` on disk was valid UTF-8; confirmed clean in Round 2 via strict UTF-8 compilation.
  2. **P1 #2 (Detail page drift when later upload sends auto brief HTML)**: `_inject_task_brief_into_run_html` returned early on existing `id="task-brief-section"`, causing the detail page to show auto text while `<run>.json` and homepage kept the explicit brief. -> **Fixed**: replace existing `<section id="task-brief-section">` in-place using the canonical brief from `<run>.json`, plus regression test covering two consecutive uploads.
  3. **P1 #3 (Explicit `--summary` path privacy)**: Explicit worker summary was not redacted for local paths. -> **Fixed**: added structural `_LOCAL_PATH_RE` redaction across `lab_guard.py`, `dashboard.py`, and `dashboard_receiver.py`.
  4. **P2 #1 (Single-quoted ID & `<body class="...">` fallback)**: Upgraded injection regex to match single/double-quoted IDs and `<body ...>` with attributes; added regression tests.
- **Round 2 Verification**:
  - Verified #1 (UTF-8 clean), #2 (fixed), #4 (fixed); flagged one residual gap on #3: the initial directory allowlist regex missed arbitrary POSIX mount paths like `/data/alice/runs/model.pt`.
  - **Applied immediately after Round 2**: generalized `_LOCAL_PATH_RE` structurally to match any multi-segment POSIX absolute path (`/[seg]/[seg]...`), `~/...`, and Windows drive paths while preserving slash notations (`R1/R2/R3`, `2/2/1/3`), with unit tests verifying `/data/alice/runs/model.pt`, `~/priv/a.log`, and `C:\Users\...` are all redacted.
  - Per `AGENTS.md` §4 (2-round audit cap), no Round 3 was opened.
