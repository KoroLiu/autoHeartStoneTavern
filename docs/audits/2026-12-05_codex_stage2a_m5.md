# Codex Read-Only Red-Team Audit — Stage 2A Milestone M5

- **Date**: 2026-12-05
- **Scope**: Task 15 (`scripts/profile_iter.py`, `tests/test_profile_iter.py`, `docs/runbooks/stage2a-node01.md`, `results/stage2a_baselines/README.md`)
- **Auditor**: OpenAI Codex CLI (`codex exec -s read-only --ephemeral -`, model `gpt-6.2-astra`, reasoning effort `high`), diff via stdin
- **Author**: Antigravity
- **Rounds**: 2 (cap per `AGENTS.md` §4). Round 1 on `7d1c9a5` (`git diff origin/main...HEAD`). Round 2 on `4b50182` (`git diff 7d1c9a5..HEAD`), checking only Round 1 fixes ("no new findings except P0").

## Resolution summary

R1 verdict **FIX-FIRST** (0 P0, 6 P1, 1 P2). R2 verdict **FIX-FIRST**: 6 FIXED (`#1`–`#4`, `#6`, `#7`), 1 NOT FIXED (`#5`), 0 NEW-P0. The remaining gap in `#5` (adding `-f` to the R3 symlink check and asserting both `r1v0_exam.jsonl.gz` and `r1v0_train.jsonl.gz` are present in `library_sha256`) was closed in the follow-up commit after R2 without opening a third Codex round (per the 2-round cap).

| R1 # | Sev | Finding (short) | R1 fix (`4b50182`) | R2 | After R2 |
|---|---|---|---|---|---|
| 1 | P1 | DDP non-zero ranks return before aggregation; top-level summary only reflects rank 0 | `dist.all_gather_object` outside timed loop; rank-mean `segments` + `per_rank` preserved (`_aggregate_across_ranks`) + TDD test | FIXED | — |
| 2 | P1 | `decisions_per_sec` used aligned samples only, undercounting collected decisions | Reports both `raw_collected_decisions`/`collected_decisions_per_sec` and `aligned_samples`/`aligned_samples_per_sec` | FIXED | — |
| 3 | P1 | `gpu_compute_frac` mislabeled CPU runs and CPU work inside `update_other` | Renamed to `rollout_env_prep_frac`, `model_and_update_frac`, `ddp_sync_frac`; GPU kernels stay in `torch_profiler` | FIXED | — |
| 4 | P1 | `--push-run` silently returned 0 when unconfigured or upload failed | Keeps local files intact and returns exit code `1` on unconfigured/failed upload + TDD test | FIXED | — |
| 5 | P1 | Step ④ did not verify R3 symlink readability or R1 library/curve digest consistency | Added R3 link checks + curves `library_sha256` & M4 smoke digest check | NOT FIXED (`-f` missing; `r1v0_train.jsonl.gz` key not asserted) | Added `test -f` and asserted `{'r1v0_exam.jsonl.gz', 'r1v0_train.jsonl.gz'} <= set(recorded)` |
| 6 | P1 | PowerShell blocks used `$env:AUTOTAVERN_LOCAL_DATA_ROOT` without setting/checking non-empty | Added assignment comment and `if (-not ...) { throw ... }` guard in Steps ③ & ⑧ | FIXED | — |
| 7 | P2 | `curl ... \| head -n 1` masked curl failure in Step ② | Replaced with `curl -IsS --max-time 5 -o /dev/null -w ...` | FIXED | — |

Defensive code beyond the plan (Codex R1): keep `_export_trace_atomic` temp-file cleanup on failure.

---

## Round 1 — raw output

```text
1. [P1] `scripts/profile_iter.py:367` — 非零 rank 在汇总前直接返回。双卡运行时，`segments` 和 `bottleneck` 只反映 rank 0，却与全局 `world_size` 和样本数一起报告。若 rank 1 的 rollout 较慢，rank 0 可能把等待时间记在 update，导致瓶颈判错。应在计时区外收集各 rank 的分段和耗时，保留逐 rank 数据，并明确全局耗时口径。
2. [P1] `scripts/profile_iter.py:292` — `iter_decisions` 使用 `aligned_samples_per_rank * world_size`，统计的是对齐后参与 PPO 更新的样本。完整 episode 采集后被对齐丢弃的决策也消耗了计时区内的时间，现有 `decisions_per_sec` 会少算实际采集吞吐。应分别报告采集决策数和更新样本数，或将现有指标明确命名为 `aligned_samples_per_sec`。
3. [P1] `scripts/profile_iter.py:390` — `gpu_compute_frac` 在 `--device cpu` 下也会把 `inference`、`backward` 和 `optimizer` 计为 GPU 计算。在 CUDA 下，整段 `update_other` 也被归入 GPU，尽管其中可以包含 CPU 工作和等待。应按实际测得的训练分段命名，GPU 算子耗时使用独立 trace 报告。
4. [P1] `scripts/profile_iter.py:450` — 显式传入 `--push-run` 时，未配置上传会直接跳过，`upload_file()` 返回 `False` 也只打印日志，最终 CLI 仍返回 0。副任务可被标记为完成，而步骤 ⑧ 拉不到汇总。应保留本地文件，并在请求上传却未成功时返回非零退出码。
5. [P1] `docs/runbooks/stage2a-node01.md:123` — 步骤 ④ 只打印 R1 考卷和曲线的当前 SHA256，没有与 M4 的基准值比较。上一行的 `ls -lh` 也能列出指向失效目标的 R3 符号链接。应对照已核实的 M4 摘要，并逐个检查三个 `.pt` 链接能解析到可读文件，再启动正式复评。
6. [P1] `docs/runbooks/stage2a-node01.md:103` — 本机命令首次使用 `AUTOTAVERN_LOCAL_DATA_ROOT` 前没有设置或检查它。新 PowerShell 会话中若变量为空，输出路径会变成当前驱动器根目录下的 `\runs`，步骤 ⑧ 又会因 Python 读取不到该变量而失败。应在步骤 ③ 给出设置示例，并在拉取前检查变量非空。
7. [P2] `docs/runbooks/stage2a-node01.md:69` — 默认 Bash 取管道末端 `head` 的退出码。镜像连接失败时，`head` 仍可返回 0，导致没有状态行，也不打印 `hf-mirror unreachable`。可让 `curl` 直接用 `--write-out` 输出 HTTP 状态并检查其退出码。

## Defensive code beyond the plan

保留 `scripts/profile_iter.py` 的 `_export_trace_atomic` 异常清理。导出中断时，它只删除本次创建的临时文件，已有 `trace.json` 仍可使用。

VERDICT: FIX-FIRST
```

---

## Round 2 — raw output

```text
#1 FIXED — 计时循环结束后才收集各 rank 的耗时。顶层 `segments` 取跨 rank 均值，`per_rank` 保留各 rank 明细。`scripts/profile_iter.py:411`、`scripts/profile_iter.py:475`

#2 FIXED — 实际采集决策数和对齐样本数分别跨 rank 求和，并各自计算每秒吞吐量。`scripts/profile_iter.py:131-132`、`scripts/profile_iter.py:159-161`

#3 FIXED — 三个占比已按实际计时范围命名为 `rollout_env_prep_frac`、`model_and_update_frac` 和 `ddp_sync_frac`。`scripts/profile_iter.py:506-508`

#4 FIXED — 显式指定 `--push-run` 时，VPS 未配置或上传失败都会保留本地文件，并返回退出码 `1`。`scripts/profile_iter.py:540-561`、`scripts/profile_iter.py:600-601`

#5 NOT FIXED — R3 的 `-r`、`-s` 检查会放过指向可读且大小非零的目录的链接，缺少 `-f`。R1 已比对现存 M4 摘要，但只遍历曲线中已有的哈希项，漏掉训练库条目仍可通过。`docs/runbooks/stage2a-node01.md:130`、`docs/runbooks/stage2a-node01.md:144-149`

#6 FIXED — 步骤③和⑧均给出 PowerShell 赋值示例，并在路径变量为空时用 `throw` 终止。`docs/runbooks/stage2a-node01.md:103-104`、`docs/runbooks/stage2a-node01.md:332-333`

#7 FIXED — 已移除 `head` 管道，改用 `curl -IsS` 配合 `-w` 打印 HTTP 状态码，连接失败会显示错误。`docs/runbooks/stage2a-node01.md:69`

VERDICT: FIX-FIRST
```
