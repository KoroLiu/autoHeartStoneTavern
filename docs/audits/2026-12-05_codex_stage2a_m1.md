# Codex Read-Only Red-Team Audit — Stage 2A Milestone M1

- **Date**: 2026-12-05
- **Branch**: `agy/stage2a` (base `claude/stage2-design`, Tasks 1–4: `provenance.py`, `stats.py`, `eval_bench.py`, `diagnose.py`)
- **Auditor**: OpenAI Codex CLI (`codex exec -s read-only --ephemeral -`, model `gpt-6.2-astra`, reasoning effort `high`)
- **Final Resolution**: All functional P0/P1/P2 findings resolved; manifest privacy refactored to structural allowlist per Koro's decision (zero paths/URLs/credentials/env vars written). Closed for M1 PR.

---

## Summary of Rounds & Resolutions

### Round 1 (baseline commit `fd01478`) — `VERDICT: FIX-FIRST`
- **P0**: None.
- **P1 (3 items)**:
  1. `src/autotavern_rl/provenance.py:142,143,150` — Manifest copied `model_cfg`, `train_cfg`, `extra` verbatim, risking leakage of paths/tokens/hostnames.
  2. `tests/test_eval_bench_split.py:50,53` — Missing full 288-task `decision_accuracy` parity comparison against pre-M1 baseline.
  3. `src/autotavern_rl/eval_bench.py:311,318` — Engine-Combat Family 5 (`B1–B6`, `R2`) read `next_opponent` instead of preserving legacy `1 if seat == 0 else 0`.
- **P2 (4 items)**:
  1. `src/autotavern_rl/eval_bench.py:222` — Clarify nullable `scores` (`list[float | None]`) for failed `apply_ops` and test mixed row.
  2. `src/autotavern_rl/eval_bench.py:36` — Expose explicit 19-scenario `VALUE_RANK` constant and reject unknown scenarios.
  3. `src/autotavern_rl/stats.py:158` — Exact Wilson CI boundary at `k == 0` (`lo = 0.0`) and `k == n` (`hi = 1.0`, fixing `k=n=19` FP rounding `< 1.0`).
  4. `src/autotavern_rl/provenance.py:158`, `src/autotavern_rl/diagnose.py:166` — Use unique temp files (`tempfile.NamedTemporaryFile`) instead of PID-only temp names.
- **Resolution (`dc26a49`)**:
  - Verified full 288-task `network/scalar` parity on fixed-seed tiny model: `decision_accuracy = 0.17963934699317008` (`diff = 0.0`), `decision_graded = 0.35856114067375777` (`diff = 0.0`), groups `policy_map=80`, `value_rank=152`, `engine_combat=56`.
  - Restored legacy Engine-Combat opponent (`1 if seat == 0 else 0`) while keeping `next_opponent` strictly for `LOOKAHEAD_SCENARIOS`.
  - Fixed all 4 P2 items with regression tests.

### Rounds 2–6 (commits `e2ac6e5`, `63fc3cf`, `8f526d1`, `1e5e353`)
- Functional findings caught and fixed across follow-up rounds:
  - `src/autotavern_rl/eval_bench.py`: Recorded per-candidate `dmg_taken` in lookahead item records; added `_assert_distinct_output_paths` checking `resolve()` + `samefile()` across `labels.jsonl`, `states.jsonl.gz`, `--out-json`, `out_answers`, and `--out-items` to prevent output/input collisions (including hardlinks).
  - `src/autotavern_rl/provenance.py`: `_default_repo_dir()` returns `None` instead of falling back to `Path.cwd()` when no `.git` ancestor exists.
  - `src/autotavern_rl/stats.py`: Single-cluster `mean_ci` / `paired_diff_ci` (`cluster is not None and n_clusters < 2`) explicitly returns `lo=None, hi=None, ci_defined=False`.
  - `tests/test_eval_bench_split.py`: Added deterministic unbalanced-scenario test (`N1` 1/1, `N2` 0/2) distinguishing macro (`0.5`) vs micro (`1/3`) accuracy.
- **Recurring regex-blacklist hardening loop on `provenance.py`**: Rounds 2–6 repeatedly surfaced hypothetical string-sanitization edge cases (`accessToken`, `file://`, `%6B` fragment encoding, sentence-ending IPv4, IPv6 in URL query).
- **Structural fix (Koro decision, 2026-12-05)**: Replaced blacklist string sanitization in `provenance.py` with explicit field allowlists (`MODEL_CFG_ALLOWLIST`, `TRAIN_CFG_ALLOWLIST`, `EXTRA_ALLOWLIST`). Manifests now emit only hyperparameters, git commit/dirty, simulator version/hashes, active text-embedding summary, seedset, GPU count, and `hostname_hash`; file paths, URLs, credentials, and unknown fields are structurally excluded by construction. Plan review cadence updated to max 2 rounds per milestone.
