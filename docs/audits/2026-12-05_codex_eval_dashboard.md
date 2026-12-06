# Codex Red-Team Audit — PFSP & R1/R2/R3 Eval Dashboard + Parallel Sharded Eval (`agy/eval-dashboard`)

- **Date**: 2026-12-05
- **Auditor**: OpenAI Codex CLI (`codex exec -s read-only --ephemeral -`)
- **Scope**: `src/autotavern_rl/dashboard.py`, `scripts/dashboard_receiver.py`, `src/autotavern_rl/eval_suite.py`, `docs/runbooks/stage2b-node01.md`, `tests/test_eval_dashboard.py`, `tests/test_eval_suite.py`
- **Review Rounds**: 2 (capped per `AGENTS.md` §4; zero P0s in either round)

---

## Round 1 (Audited commit `13185f5` vs `origin/main`)

**Verdict**: `FIX-FIRST` (0 P0, 7 P1, 4 P2)

### Round 1 P1 Findings & Resolution

| # | Location | Finding | Resolution |
|---|---|---|---|
| 1 | `src/autotavern_rl/eval_suite.py`, `docs/runbooks/stage2b-node01.md` | Shard ownership (`filtered_idx % shard_total`) drifted if early checkpoints were pruned or restored between polls. | Replaced with step-intrinsic `_shard_bucket`: `((step // step_stride) - 1) % shard_total` when `step_stride > 0`, and deterministic `blake2b(step) % shard_total` when `step_stride == 0`. Added pruning-invariance TDD test and updated runbook to `--step-stride 25`. |
| 2 | `scripts/dashboard_receiver.py`, `src/autotavern_rl/dashboard.py` | Existing `<run>.html` containing `#eval-progress-section` froze on an old snapshot when newer evals arrived on VPS. | Added `_replace_section_by_id` to refresh `#eval-progress-section` in-place whenever VPS has eval artifacts on disk, preserving `#gpu-monitor-section` and keeping `count == 1`. |
| 3 | `src/autotavern_rl/dashboard.py`, `scripts/dashboard_receiver.py` | Without `summary.json`, alphabetical fallback loading read `r2_lookahead.json` before `r2_network.json`, risking mixed-mode R2 fields. | Collected R2 metrics per checkpoint into separate mode buckets (`_r2_by_mode["network"]` vs `["lookahead"]`) and finalized strictly from one winning mode (`network` preferred). |
| 4 | `src/autotavern_rl/dashboard.py`, `scripts/dashboard_receiver.py` | `metric_keys` omitted `t1_s`, `t1_g`, `t2_g`, dropping valid T1-only or T2-greedy-only evals; T1 table cell hid greedy when sample was present. | Added all R1 fields (`t0..t4` × `sample/greedy`) to `metric_keys`, added fallback R1 chart series, and rendered `T1 (s / g)` paired cells whenever `t1_g` is present. |
| 5 | `src/autotavern_rl/dashboard.py` | Local dashboard linked to `/runs/<run>.evals.html`, which could route to a sibling run literally named `<run>.evals`. | Always emit the collision-free `/runs/<run>/evals.html` path in `dashboard.py`. |
| 6 | `src/autotavern_rl/dashboard.py`, `scripts/dashboard_receiver.py` | PFSP-only dashboards (no `evals/`) got a duplicate PFSP win-rate chart injected by the receiver. | Tagged PFSP win-rate cards with `data-chart="pfsp-winrate"` and detected both the tag and legacy chart title (`PFSP Win Rate vs Opponent Pool`) before injecting. |
| 7 | `scripts/dashboard_receiver.py`, `src/autotavern_rl/dashboard.py` | Deeply nested JSON (< 2 MiB) could raise `RecursionError` in `json.loads` and break `/` index rendering. | Upgraded `_read_small_json` to single-open bounded `read(limit + 1)` catching `(OSError, ValueError, TypeError, RecursionError)` and guarded `_load_run_evals` in `_render_index`. |

### Round 1 P2 Disposition

- **Bounded read (single open)** & **R1 y-axis max (`8.0`)** & **SVG midpoint overflow guard (`x_lo + x_span * 0.5`)** & **runbook linear-scaling estimate wording**: fixed directly alongside Round 1 fixes.
- **Remaining non-blocking P2s** (generic `vs init` label when anchor checkpoint is not `L-600`, index-page summary-only fast path, cross-worker mid-checkpoint partial-resume test): recorded in `docs/backlog.md`.

---

## Round 2 (Verified fix commit `09a6918`)

**Verdict**: 5/7 P1 **FIXED** (`#1, #2, #3, #5, #7`), 0 new P0, 2 minor residual items on `#4` and `#6`:

1. **`#4` residual**: T1 table cell chose `t1_s` over `t1_g` instead of displaying `T1 (s / g)` when both existed. -> **Fixed post-R2** in both `dashboard.py` and `dashboard_receiver.py` with TDD assertions verifying both `2.15` (`t1_s`) and `2.04` (`t1_g`) render in the table.
2. **`#6` residual**: Pre-fix PFSP-only HTML without `data-chart="pfsp-winrate"` could still receive a second PFSP chart. -> **Fixed post-R2** via `_has_pfsp_winrate_chart()` checking both `data-chart="pfsp-winrate"` and `"PFSP Win Rate vs Opponent Pool"`, verified with a dedicated TDD assertion.

All 7 P1 items and their post-R2 residuals are resolved and verified by fresh full `pytest -v` and real-data browser visual checks.
