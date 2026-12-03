# TavernBench Bridge Spike (`data/eval/states.jsonl.gz`)

Verified directly against `MCG-NJU/AutoTavern` (`tavernbench/data/eval/states.jsonl.gz`, `labels.jsonl`, and `results/eval/tavernagent/answers.jsonl`):

- **Total eval tasks:** 368 (`288` play tasks with simulator states across 30 scenarios + `80` rule-execution text tasks across 10 scenarios `E1, E2, E4, E5, R1, R3-R7` with no simulator states).
- **Exact 5 schema families for the 288 state-backed play tasks:**

| Family | Scenarios | Count | `states.jsonl.gz` keys | Policy Evaluation Bridge |
| :--- | :--- | :---: | :--- | :--- |
| **1. Action Map** | `D2, D4, N1, N2` | 80 | `state`, `map` (`{action_id: answer}`), optional `seat` (default 0) | Run `model(obs, mask)` on `seat`; pick `argmax` logit restricted to `map.keys()`, return `map[best_action]`. |
| **2. Candidate States** | `D1` | 8 | `states` (list of JSON states), `answers` | Run `model` Value Head $V(s_i)$ on each candidate state `i`; pick `argmax_i V(s_i)`, return `answers[best]`. |
| **3. Option Action Sequences** | `D3, D5, E3, O1-O5, T1-T5` | 104 | `state`, `options` (`[{'answer': ..., 'ops': [...]}]`) | For each option, copy game, apply `tavernbench.engine.apply_ops(g_copy, opt["ops"])`, evaluate `model` Value Head $V(s')$ on seat 0; pick `argmax V(s')`. |
| **4. Board Permutations** | `P1-P5` | 40 | `state`, `perms`, `answers` | For each `perm`, reorder seat 0's board in JSON state, load via `Game.from_json`, evaluate `model` Value Head $V(s_{\text{perm}})$; pick `argmax V`. |
| **5. Combat Outcome** | `B1-B6, R2` | 56 | `state`, optional `cap`, `health` (`B5`) | Pure simulator combat prediction (note: reference `tavernagent` uses 256 combat previews, e.g., `190/256 = 0.7422`). Reported **separately** from the 232 pure-neural decision tasks (`decision_accuracy` vs `full_play_accuracy`) so neural policy progress is never masked by simulator rollouts. |
