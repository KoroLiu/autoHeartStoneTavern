# autoHeartStoneTavern — Agent & Engineering Guide

Canonical project guide for all AI coding agents (Claude Code, Antigravity, Codex) working on `KoroLiu/autoHeartStoneTavern`.

## 1. Read First Before Designing or Coding
1. `docs/HANDOFF.md` — Current status, roles and review workflow, node01/VPS command templates, known pitfalls and next steps (updated at every milestone).
2. `docs/EXPERIMENT_LOG.md` — Complete verified run ledger, granular trajectories, root-cause post-mortems, and immediate Stage 2 priorities.
3. `docs/RESEARCH_AND_ROADMAP.md` — Paper (`arXiv:2610.33845`) method notes, community ablations, data compliance boundaries, and 3-stage roadmap.
4. `results/<run_name>/` — Sanitized `metrics.jsonl` and full 200-game + 288-task `TavernBench` `eval.json` archives.

## 2. Environment, Verification & Data Sync
- **Local Python env**: Conda env `autoHeartStoneTavern` (run tests with `PYTHONPATH=<repo>/src` and `AUTOTAVERN_BENCH_ROOT=<path-to-AutoTavern>/tavernbench`).
- **Mandatory pre-PR checks**:
  1. Full unit test suite: `pytest -v` (all tests must pass; never skip DDP or numerical parity checks).
  2. Privacy/hygiene scan: **zero** personal usernames, local absolute paths, server IPs, API tokens, or third-party non-redistributable datasets in tracked files.
- **Pulling latest granular GPU telemetry (Plan B2)**:
  - Remote GPU runs auto-push gzipped `metrics.jsonl` and `--push-run` `eval.json` to the user's private VPS.
  - Pull locally via `python scripts/pull_vps_data.py --list` or `--all` (reads gitignored `.env.vps.local` in repo root).
  - Large `.pt` weights (~72 MB slim / ~215 MB full) stay off Git history (use GitHub Releases for milestone weights).
- **Plain-Chinese task guide cards (Dashboard UX)**: Every new training config (`configs/*.yaml`) should define `task_brief` (`tag`, `what`, `why`, `watch` in plain Chinese, no local paths), every new side worker (`lab_guard.py --side-worker`) should pass `--summary` or register an auto-summary rule, and every VPS monitoring page must render a top-level `#task-brief-section` guide card explaining what is running, why it is running, and the 1–2 key metrics to watch (covered by unit tests).

## 3. Core RL & Distributed Invariants (Do Not Break)
- **Action Space**: Keep `factored: true` (14 action-type groups in `model.py`) + `ActionFilter` (`action_filter.py`: `move_cap=6, no_refreeze=True, cancel_cap=2`) applied identically in rollout and evaluation, with `record()` called strictly **after** `env.step()` on non-rejected actions.
- **On-Policy & DDP Safety**:
  - Store filtered masks in `RolloutBatch` so first-minibatch `max |ratio - 1.0| < 1e-4`.
  - Always subsample uniformly (`keep_idx` seeded with `iteration`) before cross-rank/chunk alignment — never prefix-slice completion-ordered episodes.
  - Keep all 3 rollout fuses (all-zero mask, consecutive rejected, `max_wave_steps`) active in both `episode_buffer.py` and rank-0 `eval_bench.py`.
- **Stage 1 -> Stage 2 Transition Trap**: `paper18m_stage1` trained without `sentence_transformers` (`text_emb = 0`). If enabling non-zero `card_text_emb.npy` on `--init-from`, zero-initialize `card_enc.text_proj.weight` first.

## 4. Mandatory Cross-Model RL Dynamics & Red-Team Audit Gate
- **Step 0 — Unguided RL Dynamics Analysis (Before Designing Stage 2 or Any Mechanism Upgrade)**:
  - Do NOT treat preliminary observations in `docs/EXPERIMENT_LOG.md` Section 4 as proven causes.
  - First pipe the raw `results/` telemetry (`metrics.jsonl`, `eval.json`) and core training/eval code (`model.py`, `ppo_train.py`, `eval_bench.py`) directly to **local OpenAI `codex` CLI (GPT)** without leading hypotheses, asking it to independently diagnose RL dynamics, credit assignment, value/policy/entropy mechanics, and prioritize mechanism-level improvements.
- **Pre-Merge Code Audit Gate**:
  - Before merging any change to training core (`model.py`, `ppo_train.py`, `episode_buffer.py`, `opponent_pool.py`, `eval_bench.py`, or stage configs), run a second read-only red-team review with a **different model family** (e.g., Claude Code / Antigravity authors -> Codex audits). UI/dashboard presentation changes, copy/tooltip edits, docs, and isolated low-risk fixes are exempt from Codex red-team audits and do not require `docs/audits/` files.
  - **Review loop cap (max 2 rounds)**: round 1 audits the full diff and ends the review if it has no P0/P1; a round 2 runs only to verify round-1 P0/P1 fixes (give Codex the round-1 findings plus the fix diff; new findings only if P0). Only P0 (breaks training correctness, data loss, real secret leak) and P1 (real bug in realistic use) block merge; P2 and speculative hardening go to `docs/backlog.md`. P1s still disputed after round 2 go to Koro; never open round 3. Prefer a structural fix (e.g., field allowlist) over patching findings one by one.
- **Windows Codex CLI tip**: `codex exec -s read-only` may fail to spawn PowerShell subprocesses inside its Windows sandbox; pipe the raw data / design doc / `git diff` directly via stdin (`... | codex exec -s read-only --ephemeral -`) and instruct it to audit strictly from stdin with file/line citations and `P0/P1/P2` + `GO / FIX-FIRST` verdict.

## 5. Compliance Boundary
- Strictly offline RL (`TavernGym`), official `TavernBench`, and read-only replay/advisor analysis. Never implement client automation, memory hooks, speed hacks, or scrape `ai-train=no` sites.
