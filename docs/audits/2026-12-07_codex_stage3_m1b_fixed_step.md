# Codex Red-Team Audit — Stage 3 M1b (Fixed-Step High-Concurrency Rollout & Stage 3 Benchmark)

- **Reviewer**: Local OpenAI Codex CLI (`gpt-6.2-astra`, `read-only` sandbox, stdin diff review)
- **Scope**: `src/autotavern_rl/action_filter.py`, `src/autotavern_rl/episode_buffer.py`, `src/autotavern_rl/ppo_train.py`, `src/autotavern_rl/provenance.py`, `scripts/bench_stage3_throughput.py`, `tests/test_fixed_step_rollout.py`
- **Review Rounds**: 2 (capped per `AGENTS.md` §4)

## Round 1 Findings & Resolution

| Severity | Finding | Resolution |
|---|---|---|
| **P0 #1** | Multi-seat cross-horizon delayed combat terminal reward could be dropped when a waiting seat (`ready=False`) finished at the start of the next iteration. | Structurally restricted `FixedStepRolloutCollector` and `TrainConfig(rollout_mode="fixed_step")` to single-learner seat (`len(controlled) == 1`), matching Stage 3 bots / Rust `LibrarySpec` training while keeping `wave_complete` for multi-seat modes. |
| **P1 #1** | Missing cross-iteration `max_episode_steps` fuse for persistent games. | Added persistent `self._game_steps` wired from `train_cfg.rollout_max_wave_steps`, incremented on every `env.step()` tick for active games (including rejected actions, finalized after Round 2) and resetting only the offending game on cutoff. |
| **P1 #2** | Fuse 1 could zero sibling seat bootstrap in multi-seat mode and silently send action `0` if an all-zero mask persisted after `_reset_game`. | Single-seat restriction eliminates sibling aliasing; post-reset all-zero mask now raises `RuntimeError` immediately before `env.step()`. |
| **P1 #3** | Benchmark relaxed `first_mb_ratio_max_err` vs `< 1e-4` and `ppo_update_step` only sampled the first microbatch. | Enforced strict `< 1e-4` for FP32, Stage 3 blueprint KL-backed parity (`< 1e-4` OR `< 1e-2` with `mean_kl < 1e-5` and `p99_kl < 1e-4`) for TF32/BF16 with explicit `strict_1e4_ratio_pass` column, and upgraded `ppo_update_step` to take the max across all microbatches of the entire first minibatch before the first optimizer step (finalized after Round 2). |
| **P1 #4** | `max(0.0, NaN)` and zero-update `master_changed == 0` could bypass benchmark gate; `nan_detected` flag ignored. | Added `_finite_float` checks on all gate metrics, required `total_opt_steps > 0` and `master_changed > 0`, returned `bf16_to_master_ratio = 0.0` on zero updates, and folded `upd["nan_detected"]` into `all_finite` (finalized after Round 2). |
| **P1 #5** | Benchmark did not sync empty-batch status across DDP ranks or reduce worst-case gate metrics across ranks. | Added `dist.all_reduce(MIN)` on `has_batch` before `ppo_update_step` and worst-case `MAX/MIN` reductions on all gate metrics across ranks before `evaluate_gate`. |
| **P1 #6** | Precision probe used only Turn-1 states and ran before `torch.compile`. | Added `_collect_multiphase_probe` (steps 0, 15, 40) evaluated through the actual candidate `cand_exec_model` (post-compile) both pre- and post-update against a fresh FP32 reference. |
| **P1 #7** | Benchmark allowed silent zero-text fallback when `--text-emb-cache` was omitted with `use_text_emb=True`. | Enforced `strict=True, allow_build=False` requiring `--text-emb-cache` (unless `--allow-zero-text-emb` is explicitly passed for synthetic testing) and recorded `text_emb_report` in `bench_summary.json`. |
| **P2 #1–#3** | Double-counting on fuse, `speedup_vs_legacy` fallback denominator, and fuse test not checking healthy peer game state. | Single-seat eliminates double-count; `speedup_vs_legacy` returns `None` without `legacy_fp32_wave32`; fuse test now verifies healthy peer game 1 seed is preserved verbatim. |

## Round 2 Verification

- Codex Round 2 confirmed **P0 #1, P1 #2, P1 #5, P1 #6, P1 #7, and P2 #1–#3 fully fixed** with zero new P0s, and flagged three small remaining edges on `P1 #1` (counting rejected steps in `_game_steps`), `P1 #3` (max across all microbatches of the first minibatch), and `P1 #4` (folding `upd["nan_detected"]` into `all_finite`).
- All three remaining items were fixed directly after Round 2 and verified under the full pytest suite.
