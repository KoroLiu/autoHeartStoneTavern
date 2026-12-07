# Codex Red-Team Audit — Stage 2D Mechanism A (`agy/stage2d-move-undo`)

- **Date**: 2026-12-07
- **Branch**: `agy/stage2d-move-undo`
- **Files audited**: `src/autotavern_rl/action_filter.py`, `src/autotavern_rl/episode_buffer.py`, `src/autotavern_rl/eval_bench.py`, `src/autotavern_rl/eval_r1.py`, `src/autotavern_rl/model.py`, `src/autotavern_rl/ppo_train.py`, `src/autotavern_rl/provenance.py`, `scripts/diagnose_move_undo.py`, `configs/model_paper_noundo.yaml`, `configs/ppo_stage2d_mA_ctrl.yaml`, `configs/ppo_stage2d_mA_noundo.yaml`, `tests/test_stage2d_move_undo.py`
- **Auditor**: local `codex exec -s read-only --ephemeral -`

## Summary

- **Round 1 Verdict**: `FIX-FIRST` (0 P0, 2 P1, 2 P2).
  1. **P1 #1 (`eval_r1.py` chunk merge condition mixing)**: `evaluate_r1` recorded only `no_immediate_move_undo_override` and `merge_r1` only checked `curve_source`, allowing chunks with conflicting effective `no_immediate_move_undo` settings to merge silently. -> **Fixed**: computed and stored effective `no_immediate_move_undo` (added `"no_immediate_move_undo"` and `"no_immediate_move_undo_override"` to `provenance.EXTRA_ALLOWLIST`, which previously stripped them, and stored top-level `no_immediate_move_undo` in `evaluate_r1` head), enforced exact equality in `merge_r1`, and added a mismatch regression test in `tests/test_stage2d_move_undo.py`.
  2. **P1 #2 (`eval_r1.py` partial legacy/new chunk dilution)**: Mixing a legacy chunk (missing `timing.learner_decisions` or `filter_hits`) with a new chunk summed missing values as `0` while dividing by all games, producing artificially low `decisions_per_game` and incomplete `filter_hits`. -> **Fixed**: required full chunk coverage for `learner_decisions` and `filter_hits` in `merge_r1` (omitting either field if any chunk lacks it), with a mixed-chunk regression test.
  3. **P2 #1 (`ppo_train.py` short-vector DDP fallback)**: On legacy short `roll_vec` calls with `world_size > 1`, falling back to local `batch.stats["filter_hits"]` would mix rank-0 local counts with global `filter_cap_hits`. -> **Fixed**: only emit local fallback when `world_size == 1`; omit `filter_hits` on legacy short vectors when `world_size > 1`.
  4. **P2 #2 (`scripts/diagnose_move_undo.py` missing `move_undo` coercion & early rounding)**: Missing per-turn `move_undo` defaulted to `0.0` (yielding bogus `-100%` delta) and `%` deltas used pre-rounded values. -> **Fixed**: preserved missing metrics as `None` and computed percentage deltas from raw unrounded means before final rounding.
  - Also added a live `ppo_update_step` + `kl_anchor` on-policy parity test verifying `first_mb_ratio_max_err < 1e-4` and `kl_anchor_total < 1e-4` when initializing a `no_immediate_move_undo=True` learner + frozen anchor from a `no_immediate_move_undo=False` checkpoint.
- **Round 2 Verdict**: **`GO`** — all 2 P1s and 2 P2s verified resolved; 0 new P0s.
