# Codex Red-Team Audit — Occupied-GPU Dashboard Visualization

- **Branch**: `agy/gpu-dashboard`
- **Audit Tool**: OpenAI Codex CLI (`codex exec -s read-only --ephemeral -`, model `gpt-6.2-astra`, reasoning `high`)
- **Review Cap**: Max 2 rounds per `AGENTS.md` §4 (no Round 3).

---

## Round 1 (`origin/main..c66f866`) — Verdict: `FIX-FIRST` (0 P0, 7 P1, 5 P2)

### P0
- None confirmed.

### P1 Findings (all 7 addressed in commit `81a5cad` + post-R2 micro-fixes)
1. **CPU training / empty `CUDA_VISIBLE_DEVICES` (`""`, `"-1"`) treated as unfiltered GPU enumeration** (`resource_monitor.py` `parse_visible_gpu_ids`, `ppo_train.py` `run_training`).
   - **Fix**: `parse_visible_gpu_ids` now distinguishes unset (`None`), explicitly empty/`-1`/`NoDevFiles` (`[]`), and unknown UUID/MIG (`None`). `DefaultSampler.__call__` skips NVML/`nvidia-smi` when `gpu_ids == []`. `ppo_train.py` passes `gpu_ids=[]` for CPU runs.
2. **Per-rank DDP physical GPU aggregation** (`ppo_train.py` `run_training`, `resource_monitor.py`).
   - **Fix**: Added `resolve_rank_gpu_id` + `aggregate_rank_gpu_ids` and gathered `(pid, rank_gpu_id)` across all DDP ranks via `dist.all_gather_object`.
   - **Residual note (documented in `docs/backlog.md`)**: On homogeneous 8× RTX 4090 (node01), integer `CUDA_VISIBLE_DEVICES` aligns 1:1 with NVML index; UUID-based matching for heterogeneous hosts with non-PCI CUDA order is tracked in backlog.
3. **Heuristic fallback padded with idle/foreign GPUs & Priority 3 lacked per-card filter** (`dashboard.py` & `dashboard_receiver.py` `select_task_gpu_ids`).
   - **Fix**: Without explicit allocation or `status_reason`, every candidate card passes the same active (`mem >= 1024 MB` or `util > 1%`) and non-foreign (`foreign_pids == 0`) filter; never pads with idle or foreign GPUs and returns `[]` on all-idle hosts.
4. **Inferred `gpu_ids` in `<run>.json` promoted to Priority 1 `explicit_gpu_ids`** (`dashboard.py` `build_summary`, `dashboard_receiver.py`).
   - **Fix**: Separated confirmed `allocated_gpu_ids` from inferred `gpu_ids`; receiver only passes `allocated_gpu_ids` to `explicit_gpu_ids`, so newer `status_reason` is never overridden by a stale heuristic guess.
5. **Malformed JSON fields (`Infinity`, `NaN`, `null`, non-list `gpus`) could crash rendering** (`dashboard.py`, `dashboard_receiver.py`).
   - **Fix**: Hardened `_as_gpu_id` (finite integer check catching `OverflowError`), `_safe_int`, `_gpu_list` (rejects non-list `gpus`), finite `x`/`iteration` filtering in SVG charts, and non-fatal exception guard around legacy HTML injection.
6. **Unbounded `stat()` + `readline()` + `read()` and full-window JSON parsing** (`dashboard.py` `load_resource_samples`, `dashboard_receiver.py` `_load_jsonl_tail`).
   - **Fix**: Switched to `os.fstat(f.fileno())` on the open FD, bounded `f.read(max_read_bytes)`, byte-level leading newline drop, and reverse parsing stopping at `max_lines`/`max_samples`.
7. **Route `/runs/<run>.gpu.html` shadowed legitimate run named `<run>.gpu`** (`dashboard_receiver.py`).
   - **Fix**: Added canonical non-colliding route `GET /runs/<run>/gpu.html`; `/runs/<run>.gpu.html` serves `<run>.gpu.html` as a training dashboard whenever that run file exists; `_gpu_page_href(..., data_dir=data_dir)` automatically routes to `/runs/<run>/gpu.html` when `run_name.endswith(".gpu")` or a sibling `<run>.gpu.html` exists.

### P2 Items
- `_run_exists` updated to include `<run>.resources.jsonl`; `_load_run_resources` picks newer `mtime`; `build_summary` passes `None` (not default `1`) when `world_size` is missing; `test_dashboard_receiver_remains_stdlib_only` upgraded to check `sys.stdlib_module_names`.
- Remaining non-blocking P2 items logged in `docs/backlog.md`.

---

## Round 2 (`c66f866..81a5cad`) — Verification Result

- **0 P0 findings**.
- **Verified Resolved**: P1 #1, P1 #4, P1 #6, and `_render_index` run-name validation order (`_RUN_NAME_RE` + `not name.startswith(".")` checked before file probing).
- **Round 2 Follow-up Micro-Fixes Applied Immediately**:
  - P1 #3: Unified per-card active + non-foreign filter for all non-explicit candidates (eliminated mixed active+idle leak when `len(observed) <= eff_ws`).
  - P1 #5: Added `_gpu_list()` guard against non-list `gpus` values (e.g. `{"resources": {"gpus": 1}}`).
  - P1 #7: Updated `_gpu_page_href(..., data_dir=data_dir)` so when both `trial` and `trial.gpu` coexist, `trial`'s GPU link routes to `/runs/trial/gpu.html`.
- **Auth Verification Note**: Verified directly in `scripts/dashboard_receiver.py` (`do_GET` checks `if not self._check_view_auth(qs): return 401` unconditionally before `/`, `/runs/<run>.html`, `/runs/<run>.gpu.html`, and `/runs/<run>/gpu.html`) and covered by automated 401 tests in `tests/test_gpu_dashboard.py`.
- **Residual Note for Koro**: P1 #2 heterogeneous non-PCI CUDA-to-NVML UUID mapping (not applicable on homogeneous 8× RTX 4090 node01; tracked in `docs/backlog.md`).
