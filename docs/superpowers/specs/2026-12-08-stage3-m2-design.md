# Stage 3 / S3-M2 Design & Implementation Spec

- **Status**: Approved (post cross-model double-blind review, 2026-12-08)
- **Branch / Worktree**: `agy/s3-m2`
- **Scope**: Patch 37.2 Rust-native `LibrarySpec` opponent library + frozen 37.2 exam suite (`R1-37.2` / `R2` / `R3-37.2`) + `first-place goal` terminal placement reward shaping.

---

## 1. Goals & Non-Goals

### Goals
1. **Strict `env_preset` propagation**: Thread `env_preset: str | None` through all library collectors, evaluators (`eval_r1`, `eval_suite`, `arena`, `eval_bench.evaluate_vs_bots`), and `ppo_train.py`, with startup `supports_preset_37_2` checks and manifest/config fingerprinting.
2. **37.2 Rust-native opponent library pipeline**:
   - Dedicated disjoint seed ranges for frozen bots-only exam (`exam_seed_base=9_500_000`) vs training (`bot_seed_base=9_000_000`, `policy_seed_base=9_200_000`).
   - Support 5-tier 37.2 exam ladder `T1..T5` (`1.0, 1.5, 2.25, 3.375, 5.0625`, with `T5` exam-only and training rungs capped `<= 3.5`), backward-compatible with legacy 4-tier 37.0.2 curves/tests.
   - Compile scaled, pre-materialized `LibrarySpec` dicts (`compile_rust_library_spec`) with `pool_copies=0`, `extras=True`, multi-rung `library_rung_mix` weights, late-turn extrapolation (`rounds 16..20`, `late=20`), per-rank `run_seed`, and zero-drop `lib_info()` / zero-error `lib_errors()` verification.
   - Wire `rust_library` config directly into `ppo_train.py` + `EnvRunner` + `FixedStepRolloutCollector` (including `index` advancement on `_reset_game` and resume SHA-256 verification).
3. **Frozen 37.2 evaluation suite (`R1-37.2`, `R2`, `R3-37.2`)**:
   - Support `backend="rust"` in `eval_r1.py` / `eval_suite.py` (default when `env_preset == "37.2"` and `has_library_spec`), using per-seat `BatchEnv` groups (`controlled=(s,)`, `library.seats = [j != s]`) and exact chunk-size-invariant game seeding (`Episode.index = (k - i * 1_000_003) mod 2^64`).
   - Record `env_preset`, `backend`, `sim_source_hash`, `lib_errors`, `lib_dropped` in manifests and `condition` strings; verify `R2` compatibility tag and `R3-37.2` preset isolation.
4. **`first-place goal` terminal placement reward shaping**:
   - Dedicated `placement_reward.py` module providing exact zero-mean, std-matched (`std = sqrt(3/7)`) reward tables (`linear`, `first_place_mild`, `first_place_aggressive`, `custom`) and pure decision-indexed linear annealing `r(place; α) = (1 - α) * linear(place) + α * target(place)` keyed on `total_decisions`.
   - Single clean `delta = shaped(pl) - linear(pl)` hook in `FixedStepRolloutCollector` (and optional parity in `collect_complete_episodes`), covering both acted-terminal and non-acting-combat-elimination paths while leaving `placement == 0` untouched and `aux_coef=0.1` placement labels unchanged.
   - Diagnostic telemetry: log current `reward_alpha`, `reward_scheme`, and value-vs-aux-head consistency gap (`V - Σ p_k · r'_k`).

### Non-Goals
- Do NOT convert live `BG37_*` replays into `PREVIEW_*` entries via heuristic name matching.
- Do NOT fork/modify Rust `taverngym-37.2` binaries (keep pinned commit `90ee2b55`).
- Do NOT run dynamic mid-stage `BatchEnv` rebuilds in `FixedStepRolloutCollector` (change rung mix at stage boundaries instead).

---

## 2. Module-Level Architecture

1. **`src/autotavern_rl/placement_reward.py`** (new):
   - `LINEAR_PLACEMENT_REWARDS` (exact `1 - 2*(p-1)/7` for `p=1..8`, `mean=0`, `std=sqrt(3/7)`).
   - `standardize_placement_rewards(raw)` -> enforces 8 finite strictly decreasing values, exact `mean=0.0`, exact `std=sqrt(3/7)`.
   - Named presets: `linear`, `first_place_mild` (raw `[1.32, 0.61, 0.22, -0.04, -0.23, -0.43, -0.62, -0.82]` standardized), `first_place_aggressive` (raw `[1.40, 0.55, 0.05, -0.15, -0.30, -0.42, -0.53, -0.60]` standardized), plus `custom` (explicit 8-float list, optionally standardized).
   - `PlacementRewardSchedule` dataclass (`scheme`, `start_decisions`, `end_decisions`, `custom_rewards`, `standardize`) with `alpha_at(total_decisions)`, `table_at(total_decisions)`, `delta_for_placement(placement, total_decisions)`.
2. **`src/autotavern_rl/rust_library.py`** (extend):
   - `derive_rank_run_seed(base_seed, rank, tag="train")` -> deterministic uint64 via blake2b.
   - `extrapolate_curve_turns(curve, target_max_turn=20, growth_window=3)` -> log-linear geometric growth clamp `[1.05, 1.35]` per turn for rounds `16..20`.
   - `compile_rust_library_spec(entries_by_turn, curves, *, seats, rung_mix, sigma=0.25, pool_size_per_round=256, k_nearest=8, run_seed=0, late=20, extras=True, seed=0, max_rung=None)` -> builds deterministic pre-materialized `LibrarySpec` with per-rung weighted draws, `pool_copies=0`, `pool_parts=[]`, and `extras` (`trinkets`, `secrets`, `buffs`), returning `(spec_dict, compile_stats)` including `frac_scale_in_0p5_to_2p0`.
   - `verify_rust_library_spec(spec, *, preset="37.2", controlled=(0,), check_steps=4)` -> instantiates a tiny `BatchEnv`, checks `lib_errors() == 0` and `lib_info()` dropped counts (`dropped_trinkets == 0`, `dropped_secrets == 0`).
3. **`src/autotavern_rl/opponent_library.py`** (extend, 100% backward-compatible):
   - Add `preset: str | None = None` to `collect_entries` and `collect_policy_entries`; include `"trinkets"` and `"secrets"` when `include_stats=True` (needed for Rust `extras=True`); persist `"env_preset"` in library metadata.
   - Extend tier curve helpers to support optional `T5` (`DEFAULT_37_2_LADDER_RATIOS = (1.0, 1.5, 2.25, 3.375, 5.0625)`, `TIER_NAMES_5 = ("T1", "T2", "T3", "T4", "T5")`) while keeping `load_tier_curves` and `relative_ladder_curves` backward-compatible for 4-tier 37.0.2 artifacts.
   - Add `early_turn_collision_report(train_entries, exam_entries, max_turn=3)` to audit board hash overlap on Turns 1–3.
4. **`scripts/build_stage3_library.py`** (new):
   - Dedicated 37.2 library + frozen exam builder:
     - Disjoint seed bases (`exam_seed_base=9_500_000` bots-only; `train_bot_seed_base=9_000_000`; `train_policy_seed_base=9_200_000`).
     - Hard asserts `taverngym_supports_37_2()`, zero `source_seed` overlap, HELD_OUT rejection, Rust `LibrarySpec` compile + `lib_errors == 0` verification across `T1..T5`, optional Firestone distribution comparison report (diagnostic only).
5. **`src/autotavern_rl/episode_buffer.py` & `src/autotavern_rl/ppo_train.py`**:
   - Wire `TrainConfig.rust_library: dict | None` (validates `library_path`, `curves_path`, `rung_mix` capped `<= 3.5` by default, `seats` disjoint from `controlled`, `pool_size_per_round`, `sigma`, `late`, `extras`, `blocked_sha256`; checks `split == "train"`, `env_preset` match, and SHA-256 parity on `--resume`).
   - Fix `FixedStepRolloutCollector._reset_game` to advance `Episode.index` past prior draws (`old_index + 1 + reset_counter * 1009`).
   - Wire `TrainConfig.placement_reward: dict | None` into `FixedStepRolloutCollector.collect` (and `collect_complete_episodes`) via single `delta` hook; compute and log `reward_alpha`, `v_vs_aux_reward_gap`, `rust_lib_errors`, `rust_lib_dropped_trinkets`, `rust_lib_dropped_secrets`.
   - Propagate `preset=train_cfg.env_preset` into `evaluate_vs_bots` calls in `_run_periodic_eval_rank0`.
6. **`src/autotavern_rl/eval_r1.py`, `arena.py`, `eval_bench.py`, `eval_suite.py`**:
   - Propagate `env_preset: str | None = None` across all four modules; assert `taverngym_supports_37_2()` when `env_preset == "37.2"`.
   - Support `T5` in `eval_r1.TIERS` (`("T0", "T1", "T2", "T3", "T4", "T5")`).
   - Implement `library_backend: str = "auto"` (`"rust"` when `env_preset == "37.2"` and `has_library_spec`, else `"python"`) in `evaluate_r1` with exact chunk-invariant `Episode.index = (k - i * 1_000_003) & 0xFFFFFFFFFFFFFFFF` seeding and `lib_errors == 0` reporting.
   - Include `env_preset`, `library_backend`, `sim_source_hash` in manifests, `eval_suite` `_config`, and `R1` `condition` string; annotate `R2` as `cross_patch_compat` when `env_preset == "37.2"`.
7. **Stage 3 Configs (`configs/`)**:
   - `configs/ppo_stage3_m2_ab_linear.yaml` and `configs/ppo_stage3_m2_ab_firstplace.yaml` (2M-decision A/B trial templates with locked TF32 256/2048 profile and plain-Chinese `task_brief`).
   - `configs/ppo_stage3_main_paper18m.yaml` (ready Stage 3 main template with `env_preset="37.2"`, `rollout_mode="fixed_step"`, `TF32`, `micro_batch_size=2048`, `rust_library`, `placement_reward`, and plain-Chinese `task_brief`).

---

## 3. Verification Gates
- Unit tests covering:
  1. `placement_reward.py`: strict monotonicity, exact zero-mean, exact `std=sqrt(3/7)`, `α=0` exact identity vs Rust `placement_reward`, `α` pure function of `total_decisions` across resume.
  2. `FixedStepRolloutCollector` live 37.2 test (8 games × 64 steps): segment reward sums match `shaped(placement)` for both acted-terminal and combat-eliminated-without-acting paths, `placement=0` gets `delta=0`, `first_mb_ratio_max_err < 1e-4`, `_reset_game` advances `index`.
  3. `rust_library.py` & `build_stage3_library.py`: `T1..T5` compilation, `rounds 16..20` extrapolation, per-rank distinct `run_seed`, training rung cap `<= 3.5`, disjoint train/exam seeds, early-turn collision report, `lib_errors == 0` and zero dropped trinkets/secrets.
  4. `eval_r1.py` Rust backend bit-for-bit chunk invariance: `n_games=16, k_offset=0` == `merge_r1(chunk[0..8], chunk[8..16])` (exact identical placements & diagnostics!).
  5. `eval_suite.py`, `arena.py`, `eval_bench.py`: `env_preset="37.2"` propagation, config/manifest mismatch guards, `R2` compatibility tag, `task_brief` dashboard tests.
- Full `pytest -v` in `autoHeartStoneTavern372` (zero failures) + privacy/hygiene scan + 1-round Codex red-team audit.
