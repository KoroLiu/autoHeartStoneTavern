# Task: independent RL-dynamics root-cause diagnosis (read-only, audit strictly from stdin)

You are an independent reviewer. Everything you need is in this stdin message: two archived PPO training runs (per-iteration telemetry + final evaluation) and the core training / evaluation source code. Do NOT try to run shell commands or open files; work only from the text below. Cite evidence as `file:line` for code and `run / iteration / column` for telemetry.

## Neutral context (facts only)
- Domain: an 8-player auto-battler card game simulator ("TavernGym", Hearthstone Battlegrounds rules v37.0.2). Each game is ~300 agent decisions; reward is based on final placement (see code for exact reward definition).
- "TavernBench" = an external benchmark of hand-built game states. 288 tasks used here: 56 combat tasks + 232 decision tasks, grouped by scenario id (B*, D*, E3, N*, O*, P*, R2, T*). How each scenario is scored by our agent is defined in `eval_bench.py`.
- Two runs, both trained from scratch, PPO, 2 GPUs (DDP), FP32:
  - `small_factored_v1`: ~3M-param model, 200 iterations (~9.9M decisions), config files included below.
  - `paper18m_stage1`: ~18M-param model, 600 iterations (~80.4M decisions), config files included below.
- One verified runtime fact: in `paper18m_stage1` the config says `use_text_emb: true`, but the training machine lacked the `sentence_transformers` package, so card text embeddings were all zeros for the whole run. In `small_factored_v1` `use_text_emb: false`.
- In `metrics.jsonl`, rows that contain `eval_*` / `tb_*` columns are periodic in-training evaluations (small sample sizes — see config `eval_bot_games`, `eval_bench_max_per_scenario` and the code). `eval.json` is the final checkpoint's large evaluation: 200 games each for 1v7 joint-greedy (`vs_bots`), hierarchical-greedy (`vs_bots_hierarchical`), stochastic sampling (`vs_bots_stochastic`), plus full 288-task TavernBench.

I am deliberately NOT giving you any hypotheses. Form your own from the data and code.

## What I want from you
1. **Observed dynamics**: describe what actually happened in each run over training (performance, value-head fit, entropy components, KL / clip fraction / early stopping, gradient norms, action distribution, decisions per game, eval vs train gap). Note anything anomalous, and how the two runs differ. Be quantitative and state sample sizes / noise levels where relevant.
2. **Mechanism-level root-cause diagnosis** from the angles of RL dynamics, credit assignment (reward, gamma/GAE over long horizons, advantage normalization), value head (targets, calibration, how it is used at eval), entropy (which entropy is regularized, per-head behaviour), policy head / action factorization, sampling vs greedy decoding, training-opponent distribution vs evaluation distribution. For every causal claim, give the evidence and a confidence level (high / medium / low), and say what observation would falsify it. Explicitly separate "supported by data" from "plausible but untested".
3. **Code-level issues**: any bugs, mismatches between rollout / training / evaluation, or design choices in the provided code that could explain the observations (file:line citations, severity P0/P1/P2).
4. **Discriminating experiments**: the cheapest diagnostics / ablations that would distinguish your competing explanations (what to log or run, expected outcome under each hypothesis). Budget: 2× RTX 4090 48 GB; a 200-iteration small run takes ~22 min, the 600-iteration 18M run took ~4h20m.
5. **Prioritized mechanism improvements for the next training stage**: ranked list, each with expected impact, cost, risk, and the evidence it rests on. Also list things you would NOT do yet and why.

Answer in Simplified Chinese prose (keep technical terms, code identifiers and metric names in English). Be direct and specific; do not pad.

---- BEGIN DATA ----
