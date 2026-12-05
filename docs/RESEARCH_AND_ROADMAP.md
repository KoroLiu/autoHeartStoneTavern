# AutoTavern Research Notes & Multi-Stage Roadmap

Distilled, sanitized reference from our December 2026 survey of:
- Original paper: *Build, Don't Play: Self-Improving LLM Research Agents Develop a Hearthstone Battlegrounds AI That Rivals Top Players* (`arXiv:2610.33845`, upstream `MCG-NJU/AutoTavern`, commit `1c2086a`, Battlegrounds `37.0.2`).
- Author (`Rizling`) technical disclosures & community reproductions (`oversized93/bg-tavern-agent`, `LIMITEDRUSH/heartstone-auto`).

---

## 1. Upstream Scope & Paper Training Method (Verified Against `arXiv:2610.33845`)

- **What `MCG-NJU/AutoTavern` open-sources**: Only the Rust simulator (`TavernGym` 37.0.2) and the 960-task benchmark (`TavernBench`). Trained `TavernAgent` weights, private opponent libraries, and training code are **not** open-sourced.
- **How the paper actually trained `TavernAgent` (Section 6 & Appendix C)**:
  - **No pure self-play**: *"Rather than self-play, the learner faces seven library seats."*
  - **Library seats**: Opponent seats do not recruit; each turn before combat, a library entry (board + hand + tier + buff counters) matching a target strength curve (`Attack + Health`) is injected via simulator `save/load`.
  - **Curriculum (`TA-1` -> `TA-23`, 23 stages)**: Started from scratch on simplified rules against difficulty-aligned libraries (*"from aligned libraries to harder ones"*), then recalibrated opponent libraries from live ladder encounters; ~300 iters (~310M decisions) per stage, `entropy_coef = 0.002`, `value_coef = 0.5`, `aux_coef = 0.1`, `clip = 0.2`, `target_kl = 0.05`, cross-stage `KL Anchor` (`0.1` for first 100 iters).
  - **TavernBench scoring nuance (Section 7)**: On next-combat / short-term scenarios, `TavernAgent`'s headline `89%` used 256-rollout combat lookahead; pure network value/policy tasks (`D1..D5, E3, N1..N2, O1..O5, P1..P5, T1..T5`) are the stricter test of strategic quality.

---

## 2. Community Reproduction Evidence (Dec 2026)

### `oversized93/bg-tavern-agent`
- **Action-space breakthrough**: Proved flat 245-action heads drown in 42 legal `Move` slots (`82–88%` moves, `97.5%` greedy loop); `move_cost` alone failed (`73% -> 68%`); **Factored Action Head + reversible `ActionFilter` (`move_cap=6, no_refreeze=True, cancel_cap=2`) + 4v4 mixed bots** solved it completely.
- **Critical scaling bottleneck discovered**: Even with strong library opponents, small policies excelled early (Turn 3–7) then stagnated from Turn 8 onward (`Tier 2.1` tempo flood or `Tier 6` boards with `280` stats vs real winners' `1307` at Turn 10). Diagnosing per-turn `tier`, `unspent_gold`, and `Attack + Health` (`diagnose_play.py`) is essential to detect this early.
- **Open-source library implementation (`bgagent/library.py`)**: Uses Firestone's public MMR-bracket `warbandStats` curves (all players -> top 1%) as difficulty rungs `d`, scaling sampled boards to hit target curves and dynamically stepping `d` up (`place < 4.0`) or down (`place > 5.0`).

### `LIMITEDRUSH/heartstone-auto`
- **Stage A**: Reached `3.061` greedy (`80.1%` Top-4, 512 paired seeds) in 80 iters (`2.63M` decisions) with `small` + Factored + `ActionFilter` + 4v4 mixed.
- **Stage B negative result (important anti-pattern)**: Injecting 49 static local NetEase Box `.hsar` games (568 unscaled boards, no hand/enchantments, no difficulty calibration) into 2 opponent seats **worsened** holdout placement (`6.133` vs `6.012` control). Static uncalibrated small board pools do not substitute for dynamic curriculum or calibrated libraries.

---

## 3. Public Data Sources & Compliance Boundaries

| Source | Content | Compliance / Usage Policy |
|---|---|---|
| **Firestone Public Stats API** (`static.zerotoheroes.com/api/bgs/...`) | Per-turn `warbandStats`, hero/card/trinket/comp stats across Top `100/50/25/10/1%` MMR | Personal non-commercial research only (per Firestone developer). **Never commit/redistribute raw files in Git.** Great for calibration targets & diagnostic benchmarks. |
| **Local NetEase Box Replays** (`Documents/HSAng/replays/*.hsar`) | User's own match history; turn-by-turn opponent boards, stats, golden flags | Cleanest legal source (user's own files). Keep raw replays outside Git. |
| **BattleBytes** (`battlebytes.net`) | Small public set (~37 replays on `37.0.2`, 5,300–6,500 MMR) | Small sample; honor site ToS; spot-check only. |
| **Nomi (`nomi.gg`)** | Turn-by-turn JSON replays | **DO NOT SCRAPE / DO NOT USE FOR AI TRAINING** (`robots.txt` explicitly sets `ai-train=no`). |
| **Live Game Client** | Offline RL & read-only advisor/replay only | **Strictly no client automation, memory reading/writing, speed hacks, or anti-cheat bypass.** |

---

## 4. Three-Stage Training Roadmap

- **Stage 1 (Completed — `paper18m_stage1`)**: 18M Factored Entity Transformer + `ActionFilter` in `4v4` mixed bot lobbies. Reached `1.775` greedy 1v7 (`96.5%` Top-4, `50.5%` Top-1), while full 288-task `TavernBench` decision accuracy was `32.5%` (vs `37.4%` for 22-min `small_factored_v1`), `Upgrade = 0.70%`, `Refresh = 18.5%`, `Sell = 0.03%`, `norm_ent = 0.178`, and `text_emb` fell back to zeros due to missing `sentence_transformers`.
- **Stage 2 (Next — Codex RL Dynamics Audit -> Mechanistic Upgrade)**:
  0. **First**: Pass raw `results/` telemetry + code (unanchored) to **GPT / Codex** for independent RL dynamics & mechanism root-cause diagnosis before locking Stage 2 design.
  1. Candidate engineering building blocks (re-prioritize per Codex diagnosis): `diagnose_play.py` (Turn 1–12 tier, board size, unspent gold, sell rate, total `Attack + Health`), `--init-from` + cross-stage `KL Anchor` (`anchor_coef = 0.1` for first 100 iters) + best-`TavernBench` checkpoint pinning, and `opponent_pool.py` (PFSP historical snapshots) vs difficulty-calibrated opponent library (paper Appendix C style).
- **Stage 3 (High-MMR Push & Open-Source Release)**:
  - 8-seat PFSP league / calibrated high-MMR ladder + `KL Anchor` + `amp_bf16` throughput A/B (verified across seeds before enabling) + full 288-task `TavernBench` tracking + clean public weight release via GitHub Releases (`policy_only.pt`, ~72 MB).
