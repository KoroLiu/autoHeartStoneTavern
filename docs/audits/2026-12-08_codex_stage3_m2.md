# Codex Red-Team Code Audit: Stage 3 / S3-M2 (Single-Round)

- **Date**: 2026-12-08
- **Auditor**: OpenAI Codex CLI (`gpt-6.2-astra`, read-only stdin diff audit per `AGENTS.md` §4)
- **Initial Verdict**: `FIX-FIRST` (2 P0, 4 P1, 2 P2)
- **Post-Fix Status**: All 2 P0, 4 P1, and 1 P2 fixed structurally with regression unit tests; remaining P2 logged in `docs/backlog.md`.

---

## Findings & Verified Fixes

### P0
1. **`scripts/build_stage3_library.py` could overwrite frozen exam artifacts before verification / leave mixed artifacts on failure**:
   - **Fix**: Refuse overwriting any existing Stage 3 artifact in `out_dir` (requiring a fresh versioned directory for new frozen exam releases), validate `reference_curves` up front before collecting or writing anything, stage all 4 outputs in `out_dir/.staging.<pid>`, run full `T1..T5` Rust `LibrarySpec` verification, and publish atomically only after all checks pass.
2. **External `--reference-curves` / `--curves` could bypass train/exam isolation (e.g., legacy curves anchored on `train + exam`)**:
   - **Fix**: Added shared `validate_stage3_curves_meta(...)` in `src/autotavern_rl/opponent_library.py` and enforced it in BOTH `scripts/build_stage3_library.py` and `src/autotavern_rl/ppo_train.py`: verifies `env_preset`, `curve_source == "sim_bot_relative"`, `T1..T5` completeness, and rejects any curve whose `library_sha256` provenance references an `exam` filename.

### P1
1. **`ppo_train.py --resume` could silently change `placement_reward` schedule or `rust_library` compilation parameters (`sigma`, `pool_size_per_round`, `k_nearest`, `late`, `extras`, `seats`, `seed`)**:
   - **Fix**: Saved canonical `reward_schedule_fingerprint` (`PlacementRewardSchedule.resume_fingerprint()`) and `rust_library_fingerprint` in full checkpoints and enforced strict equality on `--resume` (requiring `--init-from` for intentional objective/pool switches).
2. **Runtime `rust_lib_errors` / dropped extras aggregated after `ppo_update_step()`**:
   - **Fix**: Moved cross-rank `all_reduce(SUM)` for `(rust_lib_errors, rust_lib_dropped_trinkets, rust_lib_dropped_secrets)` strictly **before** `ppo_update_step()`, aborting in lockstep across all ranks before any weight update when `rust_lib_errors > 0` or `fail_on_dropped` detects drops.
3. **4-tier reference curves could pass `build_stage3_library.py` and fail later on `T5` R1 evaluation**:
   - **Fix**: `validate_stage3_curves_meta(..., require_t5=True)` enforces all 5 tiers `T1..T5` before collection and verifies all 5 tiers in `rust_verify`.
4. **Rust R1 `merge_r1` multiplied compiled-pool `scale_n` / `scale_in` by chunk count**:
   - **Fix**: In `src/autotavern_rl/eval_r1.py::merge_r1`, when `library_backend == "rust"`, keep the single shared compiled pool's `scale_n` and `scale_in` constant across chunks instead of summing duplicates.

### P2
1. **`sample` decoding per-game chunk invariance**: Pre-existing Stage 2A `torch.manual_seed(seeds[0])` design; logged in `docs/backlog.md`.
2. **Built-in preset `standardize=False` contradiction**: Rejected in `src/autotavern_rl/placement_reward.py::validate_placement_reward_cfg` (built-in presets are always standardized; use `scheme="custom"` for unstandardized curves).
