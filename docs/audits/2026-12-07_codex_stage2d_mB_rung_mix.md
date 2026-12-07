# Codex Red-Team Audit — Stage 2D Mechanism B (`agy/stage2d-mB-mix`)

- **Date**: 2026-12-07
- **Branch**: `agy/stage2d-mB-mix`
- **Files audited**: `src/autotavern_rl/opponent_library.py`, `src/autotavern_rl/ppo_train.py`, `src/autotavern_rl/provenance.py`, `configs/ppo_stage2d_mB_ctrl325.yaml`, `configs/ppo_stage2d_mB_mix325_375.yaml`, `tests/test_stage2d_mB_rung_mix.py`
- **Auditor**: local `codex exec -s read-only --ephemeral -`

## Summary

- **Round 1 Verdict**: `FIX-FIRST` (0 P0, 2 P1, 3 P2).
  1. **P1 #1 (`opponent_library.py` 3+ rung remainder bias)**: Weighted sampling without replacement (`rng.choice(..., replace=False)`) biased inclusion probabilities when `rem >= 2` (e.g., `40/40/20` on `n=32` gave 46.67% instead of 40.0% to the third rung). -> **Fixed**: replaced with exact unbiased systematic stratified sampling (`u + k` at unit intervals over cumulative fractional remainders) + 10,000-wave 3-rung regression test.
  2. **P1 #2 (`ppo_train.py` & `opponent_library.py` `--resume` display-string collision)**: Comparing 2-decimal display strings allowed `3.249/3.751` to resume a `3.25/3.75` checkpoint and merged `library_rung_counts` keys. -> **Fixed**: stored lossless normalized pairs in checkpoints, preferred raw `train_cfg.opponent_mix.library_rung_mix` on resume, added lossless `format_rung_key()`, and added `3.249/3.753` fine-grained mismatch test.
  3. **P2 #1 (`1e308` weight sum overflow)**: Pre-scaled weights by `max_w` before summing in `normalize_rung_mix` + unit test.
  4. **P2 #2 (`4.0000004` out-of-range rung rounded into `[1, 4]`)**: Validated `[1.0, 4.0]` on raw float before rounding to 6 decimals + unit test.
- **Round 2 Verification**:
  - Verified P1 #1 (3-rung systematic rounding), P2 #1 (`1e308` overflow), and P2 #2 (`4.0000004` range check) all fixed cleanly, with 0 new P0s.
  - Flagged one residual edge case on P1 #2: `rung_mix_equal` used `abs_tol=1e-9`, which would still allow a tiny weight-only shift (`0.5/0.5 -> 0.5000000005/0.4999999995`).
  - **Applied immediately after Round 2**: switched `rung_mix_equal` to exact float-tuple equality on the identically normalized outputs of `normalize_rung_mix`, and added both unit and `--resume` weight-only mismatch regression tests.
  - Per `AGENTS.md` §4 (2-round audit cap), no Round 3 was opened.
