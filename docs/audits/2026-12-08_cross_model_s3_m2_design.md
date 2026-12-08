# Cross-Model Double-Blind Design Review: Stage 3 / S3-M2

- **Date**: 2026-12-08
- **Participants**: Antigravity (primary architect, blind independent commit prior to external call) + local Claude CLI (`claude -p --tools Read,Glob,Grep --permission-mode plan`, zero-anchor neutral factual brief)
- **Scope**: Stage 3 / S3-M2 — Patch 37.2 Rust-native `LibrarySpec` opponent library & training integration, frozen 37.2 evaluation suite (`R1-37.2` / `R2` / `R3-37.2`), and `first-place goal` terminal placement reward shaping.

---

## 1. Mutual Consensus (Independent Convergence)

1. **Engine-native 37.2 snapshots + iterative policy trajectories (reject `BG37_* -> PREVIEW_*` replay conversion)**:
   - Direct catalog probe on `taverngym-37.2` (`4,287` cards): `BG37_*` = `0`, `PREVIEW_*` = `304` (`tools/overlays/preview.json`, 2026-11-23 early look).
   - Direct ID lookup on 202 archived 37.2 (`buildNumber=258741`) replays hits only `963 / 1,387` (`69.4%`) minions (`40 / 202` complete boards). Name-based heuristic conversion risks silent stat/script mismatch.
   - Decision: Build S3-M2 libraries strictly from engine-native `preset="37.2"` trajectories (bots for the frozen exam and initial base; non-held-out 37.2 policy trajectories added to training pools across Stage 3 phases). Use Firestone 37.2 stats/replays strictly as external distribution diagnostics.
2. **Engine-bot relative ladder curves (reject raw Firestone `curves_37.2.json` as T1–T4 targets)**:
   - Raw `curves_37.2.json` is non-monotonic across MMR brackets (Turn 10: `T3=923 < T1=978 < T2=1166`; Turn 15: `T4=7171 < T3=7453 < T1=7776 < T2=8816`) and 5×–15× above engine-bot scale (`528` at Turn 15).
   - Decision: Anchor relative ladder tiers to strictly monotonic 37.2 engine-bot turn medians (`4 -> 528` across Turns 1–15, climbing to Tier 5 by Turn 9 and Tier 6 by Turn 11).
3. **Mandatory `env_preset="37.2"` propagation and startup capability gates (P0)**:
   - Legacy gaps identified in `opponent_library.py:104, 217`, `eval_r1.py:349`, `arena.py:115`, `eval_bench.py:672`, and `ppo_train.py:944, 964`.
   - Record `env_preset` and `sim_source_hash` in every library metadata, eval manifest, and `eval_suite` config fingerprint; assert `taverngym_capabilities()["supports_preset_37_2"]` when `preset="37.2"`.
4. **Rust-native `LibrarySpec` wired into both `FixedStepRolloutCollector` and `R1-37.2`**:
   - Eliminates Python `save/load` round-trips, guarantees train/eval injection parity, and enforces `lib_errors() == 0` and zero dropped trinkets/secrets (`lib_info()`).
5. **`R2` & `R3` positioning under 37.2**:
   - `R2` (`TavernBench` 288 tasks) loads `288/288` cleanly via `adopt_card_table`, marked as cross-patch compatibility diagnostic (tasks originate from 37.0.2).
   - `R3-37.2` propagates `env_preset="37.2"` and isolates 37.2 (`N_CARDS=4288`) reference pools from 37.0.2 (`N_CARDS=3984`) weights.
6. **Python-side zero-mean, std-matched `delta` terminal placement reward shaping**:
   - `ppo_train.py:476` normalizes advantages globally, so matching linear reward's `mean=0.0, std=sqrt(3/7)≈0.654654` preserves value-head scale and `value_coef=0.5` balance without modifying Rust.
   - Apply `delta = shaped(place) - linear(place)` in `episode_buffer.py` across both acted-terminal and non-acting-combat-elimination paths while leaving `placement == 0` (truncation) untouched and keeping the 8-class `aux_coef=0.1` placement head reward-independent.

---

## 2. Verified & Adopted From Claude Independent Review

1. **P0 Rust `LibrarySpec::game_seed(gi, index)` chunking/pairing hazard (`batch.rs:254-259`)**:
   - Verified: `game_seed` hashes `run_seed` and `(gi * 1_000_003 + index) mod 2^64`, ignoring `Game.seed`. Naive chunked `eval_r1` would break chunk-merging invariance.
   - **Structural fix verified against `batch.rs:558-575, 783-800`**: 37.2 `BatchEnv` initializes in `HeroSelect` (`turn=0`, `lib_turn=None`, zero library draws performed) and `BatchEnv::load` preserves `Episode.index`. Setting `state["index"] = (k - i * 1_000_003) & 0xFFFFFFFFFFFFFFFF` when loading game `k` into slot `i` guarantees `(i * 1_000_003 + index) mod 2^64 == k` identically across any chunk size or `k_offset`.
2. **P1 Per-rank `run_seed` decorrelation & `_reset_game` episode-index advance**:
   - Verified: shared `run_seed` across DDP ranks causes correlated library opponent draws; `_reset_game` loading `index=0` replays initial draws. Fixed by hashing `(train_cfg.seed, rank)` for `run_seed` and incrementing `index` on `_reset_game`.
3. **Static multi-rung `LibrarySpec` weights within a stage (no mid-run `BatchEnv` rebuild)**:
   - Verified: `PyBatchEnv` exposes no `set_library()`, and rebuilding 256 games mid-run synchronizes all games to Turn 1. Compiling `library_rung_mix` into weighted per-round `LibPool` entries avoids Turn-1 synchronization spikes and supports exact checkpoint resume.
4. **Dedicated bots-only exam seed range + exam-only `T5` (`×5.0625`) + training rung cap (`≤ 3.5`)**:
   - Preserves frozen exam independence across iterative policy-library upgrades and ensures headroom for 300M-decision Stage 3 training; reports Turn 1–3 exact-board collision rate.
5. **Late-turn extrapolation for rounds 16–20 (`late=20`)**:
   - Prevents learners from exploiting static Turn-15 boards in extended games (`batch.rs:270`), extrapolating via geometric Turn 13–15 growth (~`1.20×`/turn).
6. **Decision-indexed `α` annealing + `V` vs aux-head expected reward diagnostic (`Σ p_k · r'_k`)**:
   - `r(place; α) = (1 - α) * linear(place) + α * target(place)` keyed purely on `total_decisions` for resume determinism, paired with logging `v_vs_aux_reward_gap` to detect value-head lag during the ramp.

---

## 3. Verified Corrections & Approved Decisions

1. **Additional source gap caught on verification**: `eval_bench.py:672` (`evaluate_vs_bots`) and `ppo_train.py:944, 964` also omitted `preset`; included in the mandatory propagation pass.
2. **Exact numerical standardization of reward table**: Claude's hand-computed table had `mean=+0.00125, std=0.6576`; programmatically standardized to exact `mean=0.0, std=sqrt(3/7)=0.654654` (`first_place_mild`: `[+1.3129, +0.6061, +0.2178, -0.0411, -0.2302, -0.4293, -0.6185, -0.8176]`).
3. **Approved defaults**:
   - Default first-place preset: `first_place_mild` (~2.3:1 4th→1st vs 4th→7th ratio), with `first_place_aggressive` (~4:1) and `custom` supported in config.
   - Verification split: full unit tests + 8-game 64-step live 37.2 integration tests + 1-round Codex red-team audit locally; full 37.2 library generation, throughput re-benchmark, and 2M-decision A/B trial packaged for `node01` 4×4090 execution.
