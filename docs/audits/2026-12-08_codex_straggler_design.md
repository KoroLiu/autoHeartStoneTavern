# Codex Cross-Model Audit: 4×RTX 4090 GPU-7 Straggler Diagnosis & Design Gate (2026-12-08)

- **Auditor**: Local OpenAI `codex` CLI (`gpt-6.2-astra`, `-s read-only --ephemeral`)
- **Context**: `s3_m3a_warmup_paper18m` (4v4 fixed-step, GPUs `[4,5,6,7]`) exhibited 70/200 stalled iterations (`62s–140s`, concentrated continuously at iters `131–190`, then recovering instantaneously at iter `191` with zero restart/config change), with `482/946` 10-second resource samples showing GPU 7 (`rank 3`) at `<10%` util (`18–56W`) while GPUs 4/5/6 sat at `100%` util (`85–95W`, consistent with NCCL spin-wait). Earlier `s3_m2_ab_linear` (`1v7`, `local_len == aligned_len == 65,536`) also hit `gap = 31–41s` on iters 2–3 (`6` samples on GPU 7) with zero `update_s` increase; later `s3_m2_ab24_linear` and `s3_m2_ab24_firstplace` (`1v7`, 24 iters each) ran cleanly (`med = 24.0–24.4s`, `0` GPU-7 stalls).
- **Verdict**: **`ADJUST`** — keep locked `s3_tf32_fs256_mb2048` preset; prioritize read-only per-rank outer-stage timing + startup topology diagnostics (`Fix 3`), isolated zero-copy `keep_idx` indexing with strict microbatch equivalence tests (`Fix 1`), and decoupled `OMP_NUM_THREADS` / `RAYON_NUM_THREADS` knob (`Fix 4`); **defer** mutable pre-allocated `FixedStepRolloutCollector` buffer rewrite (`Fix 2`, two conditional P0s: batch ownership aliasing and GAE segment ordering) and speculative `taskset` / `MALLOC_ARENA_MAX` / `gc.collect()` tweaks until per-rank stage telemetry confirms where stalls actually land.

## Key Audit Findings & Engineering Actions Taken

1. **Root-Cause Precision (Avoid Premature Attribution)**:
   - Existing telemetry isolated the stall path to `rank 3 / GPU 7`, but could not distinguish between post-loop `diag_acc.summary()`, final `np.concatenate` packing, temporary object deallocation, `_sync_stop_flag` / `rust_err_t` collective wait, or host scheduling/reclaim pressure.
   - Inside `ppo_update_step`, `t_ddp_sync ≈ 0` could coexist with `+23–35s` update wall time because `keep_idx` slicing, `_global_normalize_advantages`, `_compute_explained_variance`, and `adv_vec.cpu().numpy()` readback were outside `t_ddp_sync`.
   - **Action (`Fix 3`)**: Added disjoint per-rank timings (`t_diag_summary`, `t_batch_pack`, `t_rollout_wall`, `t_pre_upd_sync`, `t_align_copy`, `t_norm_sync`, `t_post_kl`, `t_upd_other`, `t_update_wall`) plus per-rank `local_len` & `trimmed` flag — piggybacking on existing `_gather_per_rank` calls with **zero** added barriers, collectives, or `cuda.synchronize()` calls. Added read-only startup `rank_topology.json` (hashed GPU UUID, thread counts, CPU affinity, Linux `Cpus_allowed_list`/`Mems_allowed_list`).

2. **CPU Allocation & `lab_guard.py` Discipline**:
   - Do **not** increase CPU threads beyond `16/GPU` (normal `t_env_step` is already `1–2s` = 4–8% of iteration time; increasing `OMP_NUM_THREADS` cannot fix memory reclaim or bad placement).
   - Keep `taskset` unchanged until `rank_topology.json` logs actual host topology on `node01`.
   - **Action (`Fix 4`)**: Decoupled optional `omp_threads_per_gpu` (`configs/lab_guard.yaml` & `--omp-threads-per-gpu`) from `RAYON_NUM_THREADS` while preserving `threads_per_gpu` as the default, enabling clean reversible single-factor `OMP=2, RAYON=16` A/B testing.

3. **Zero-Copy `keep_idx` Alignment (`Fix 1`)**:
   - Eliminates the `~0.88 GB/rank` pre-copy of `features`, `cards`, and `action_mask` whenever `aligned_len < local_len` (e.g., 4v4 warmup or uncapped batches), mapping `obs_idx = keep_idx[logical_idx]` strictly for those 3 original-`batch` arrays in both the PPO microbatch loop and `_post_update_kl`, while keeping already-sliced 1D targets indexed by `logical_idx`.
   - **Conditional P0 Gate**: Verified via exact all-microbatches row parity + full PPO update loss/KL/parameter equivalence unit tests (`tests/test_straggler_diag_and_zerocopy.py`).
   - **Note for 1v7 `S3-M3b`**: When `local_len == aligned_len == 65,536`, trimming does not trigger (`trimmed = 0.0`); `Fix 1` protects 4v4 / over-budget batches and costs zero overhead when `keep_idx is None`.

4. **Deferred (`Fix 2` & Speculative Knobs)**:
   - Deferred mutable/reusable `FixedStepRolloutCollector` buffers until `t_batch_pack` is measured on `node01` (avoids batch ownership aliasing and GAE segment-order risks right before the 7h `S3-M3b` run).
   - Deferred `MALLOC_ARENA_MAX=4`, `taskset` changes, and periodic `gc.collect()` (not recommended without targeted evidence).

5. **7-Hour Wall-Clock Budget Note (`S3-M3b`)**:
   - At observed 1v7 steady-state `24.0–24.4s/iter`, `1,100` iterations take `~7h 20m–7h 27m` (strict `<= 7.0h` requires `<= 22.91s/iter` or `~1,000–1,030` iterations). Flagged for user/run planning.
