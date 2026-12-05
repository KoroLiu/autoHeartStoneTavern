# Codex Read-Only Red-Team Audit — Stage 2B Milestone B1

- **Date**: 2026-12-05
- **Scope**: Stage 2B Tasks 1–3 (`eval_r1.py` `move_undo`/`sell_utilization` + EndTurn rejection fix, `scripts/diagnose_r2.py`, `model.py` FP32 head isolation under autocast, `scripts/bench_precision.py`, `stats.SEEDSET_FINAL`, `ppo_train.py` `max_aligned_decisions_per_iter`, `provenance.py`, tests)
- **Auditor**: OpenAI Codex CLI (`codex exec -s read-only --ephemeral -`, model `gpt-6.2-astra`, reasoning effort `high`), diff via stdin
- **Author**: Antigravity
- **Rounds**: 2 (cap per `AGENTS.md` §4). Round 1 on `c346972` (`git diff origin/main...HEAD`). Round 2 on `8fc20c9` (`git diff c346972..HEAD`), checking only Round 1 fixes ("no new findings except P0").

## Resolution summary

R1 verdict **FIX-FIRST** (0 P0, 5 P1, 1 P2 + 1 defensive-code removal). R2 verdict **FIX-FIRST**: 6 FIXED (`#1`, `#2`, `#4`, `#5`, `#6`, `#7`), 0 NEW-P0, 1 minor precedence gap on `#3` (when both parity gate and `--push-run` fail simultaneously, exit code `2` should take precedence over `1`), closed immediately after R2 with test coverage without opening a third Codex round.

| R1 # | Sev | Finding (short) | R1 fix (`8fc20c9`) | R2 | After R2 |
|---|---|---|---|---|---|
| 1 | P1 | `compile` cells probed eager `base_model` before `torch.compile` | Probe a fresh compiled copy of `init_state` after the timed loop | FIXED | — |
| 2 | P1 | `_probe_outputs` masked illegal logits before checking `illegal_prob_max` | Compute `log_softmax` directly on returned logits + TDD leaky-model test | FIXED | — |
| 3 | P1 | `bench_precision.py` returned 0 on parity gate failure | Return exit code `2` on parity failure (keeps JSON saved/uploaded) | NOT FIXED (upload failure `1` checked before `2`) | Swapped precedence so parity failure always returns `2` + test |
| 4 | P1 | Global vs per-rank contract of `max_aligned_decisions_per_iter` untested for `world_size > 1` | Clarified global contract in `TrainConfig` + added `world_size=2` unit test (128 -> 64/rank) | FIXED | — |
| 5 | P1 | CPU runs silently skipped `torch.compile` while reporting `compile=True` | Refuse CUDA-only cells (`fp32_compile`, `bf16_eager`, `bf16_compile`) on CPU + test | FIXED | — |
| 6 | P2 | All-illegal Policy-Map items included in `argmax` vs `probsum` comparison | Separated `n_all_illegal` and compared only on `n_legal_tasks` | FIXED | — |
| 7 | Cleanup | Silent skip on shape mismatch in `compute_bf16_rounding_stats` | Raise `ValueError` on shape mismatch + test | FIXED | — |

---

## Round 1 — raw output

```text
1. [P1] `scripts/bench_precision.py:250` — 两个 `compile` 组都用 `base_model` 测 KL 和 value，实际的 `torch.compile` 在第 258 行才执行。即使编译改变了策略分布，仍可能通过门禁。应使用相同初始权重，对实际编译模型取样，并把探测与冷启动计时隔开。
2. [P1] `scripts/bench_precision.py:124` — 探测代码先把非法动作的 logits 覆盖为 `-inf`，再检查非法概率是否为零。即使模型漏掉掩码，这项检查也会通过。应直接对模型返回的 logits 做 softmax，再用掩码读取非法位置的概率。
3. [P1] `scripts/bench_precision.py:470` — 任一组 `parity_gate_passed=False` 时，只要没有上传失败，命令仍返回 `0`，自动化流程会把失败的基准当作成功。保留 JSON 报告，并让 rank 0 在任一组未通过时返回非零。
4. [P1] `src/autotavern_rl/ppo_train.py:360` — 按题述的**每个 rank 上限**，配置 `128`、使用两个 rank 时，每个 rank 应最多取 `128` 条。这里先除以 `world_size`，导致每个 rank 最多取 `64` 条。若配置单位是每个 rank，应直接用配置值限制 `min_len`；若设计单位确为全局，则应明确该契约。现有单 rank 测试无法区分这两种行为。
5. [P1] `scripts/bench_precision.py:257` — `--device cpu` 配合默认四组配置时，两个 `compile` 组跳过编译，报告却仍写入 `compile=True`。应实际执行 CPU 编译，或将这些组标为不支持并排除其加速比。
6. [P2] `scripts/diagnose_r2.py:140` — 当 `map` 里没有合法动作时，第一个非法动作仍会成为 `best_a`，随后两种方法都用它的答案计分，可能凭映射顺序得分。应单列此类题的数量，仅对至少有一个合法映射动作的题比较准确率。

## Defensive code beyond the plan

- **保留** `scripts/diagnose_r2.py:57` 的标签校验及第 59 行的重名检查。标签直接用于输出文件名，这两处能防止路径越界和同名覆盖。
- **移除** `scripts/bench_precision.py:87` 对参数形状不匹配的静默跳过。快照来自同一个模型，形状变化时应报告参数名并报错，否则舍入统计会悄悄缩小分母。

VERDICT: FIX-FIRST
```

---

## Round 2 — raw output

```text
#1 FIXED  
#2 FIXED  
#3 NOT FIXED — `scripts/bench_precision.py:475` 中，若上传和 parity gate 同时失败，会先返回 `1`，未按要求返回 `2`。  
#4 FIXED  
#5 FIXED  
#6 FIXED  
#7 FIXED  

VERDICT: FIX-FIRST
```
