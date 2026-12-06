# Codex Red-Team Audit — Side-Worker Queue & Active Eval Visibility (`agy/side-worker-queue-ui`)

- **Date**: 2026-12-06
- **Auditor**: OpenAI Codex CLI (`codex exec -s read-only --ephemeral -`, `gpt-6.2-astra`)
- **Scope**: `src/autotavern_rl/dashboard.py`, `src/autotavern_rl/lab_guard.py`, `scripts/run_side_worker.sh`, `scripts/dashboard_receiver.py`, `tests/test_side_worker_dashboard.py`
- **Review Rounds**: 2 (capped per `AGENTS.md` §4)

---

## Round 1

**Verdict**: `FIX-FIRST` (1 P0, 4 P1, 6 P2)

| # | Severity | Finding | Resolution |
|---|---|---|---|
| 1 | P0 | Unbounded `workers/*.json` file accumulation on disk and unbounded API/HTML listing. | Added `_MAX_WORKER_FILES = 128`, `_WORKER_TERMINAL_RETENTION_S = 7d`, `_prune_side_workers` under `lock` on every `POST /upload_worker`, and `limit` cap on `_load_side_workers`. |
| 2 | P1 | Malformed `AUTOTAVERN_DASHBOARD_PUSH_URL` or `Request` construction errors happened outside `try/except`, potentially interrupting side workers before queuing. | Wrapped full URL validation (`http`/`https` + netloc), payload build, and request send inside `try/except Exception` in `push_side_worker_status_if_configured` and enqueue guard in `lab_guard._push`. |
| 3 | P1 | Synchronous heartbeat HTTP push ran before `detect_foreign_collision`, risking delayed GPU yield if VPS was slow. | Added single-slot non-blocking background `_LatestStatusPusher` thread in `lab_guard.py` and moved collision detection ahead of heartbeat submission; verified with slow-uploader yield latency test (`< 0.5s`). |
| 4 | P1 | Abandoned `running` eval summaries stayed marked as active `正在评估` forever. | Recorded summary `mtime` in `_load_run_evals`; running summaries older than `_EVAL_RUNNING_STALE_S = 3600s` now render as `评估待确认` / `已超时待确认`. |
| 5 | P1 | Lone Unicode surrogates in `detail` / `reason` could bypass validation and fail UTF-8 encoding. | Added `_clean_utf8_text` checking strict UTF-8 encoding and rejecting invalid payloads with HTTP 400 before disk write. |

### P2 Disposition
- **Fixed directly**: `#6` (distinguished signal stop vs exception failure in `lab_guard.py`), `#8` (`pending_count` defaults to `None` when `pending` list is absent), `#9` (strict ASCII decimal parser `_parse_ascii_uint` and lazy summary generation when telemetry is enabled), `#10` (`.sw-tbl td.sw-detail` CSS specificity), `#11` (per-link `?key=` assertion on `.sw-link` and `.sw-ev-chip`).
- **Deferred to `docs/backlog.md`**: `#7` (monotonic `(instance_id, seq)` ordering for concurrently reused worker names).

---

## Round 2 (Final Verification)

**Verdict**: **`GO`** — All 5 P0/P1 findings verified **`FIXED`**, zero new P0 findings.
