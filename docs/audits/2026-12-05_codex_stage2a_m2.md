# Codex Read-Only Red-Team Audit — Stage 2A Milestone M2

- **Date**: 2026-12-05
- **Scope**: Tasks 5, 6, 12 (`ppo_train.py`, `episode_buffer.py`, `action_filter.py`, `diagnose.py`, `resource_monitor.py`, `checkpoint.py` + tests)
- **Auditor**: OpenAI Codex CLI (`codex exec -s read-only --ephemeral -`, model `gpt-6.2-astra`, reasoning effort `high`), diff via stdin
- **Author**: Claude Code (Antigravity wrote the initial Task 5 failing tests before its quota ran out)
- **Rounds**: 2 (cap per plan). Round 1 on `7014d69` (`git diff origin/main...HEAD`); Round 2 only checks the Round-1 fixes (`git diff 7014d69..5e398c1`).

## Resolution summary

| R1 # | Sev | Finding | Fix | R2 |
|---|---|---|---|---|
| 1 | P0 | Slim re-saved after resume replay inherits name-only upload mark → pruned while VPS has old weights | `.uploaded` stores `name<TAB>sha256`; `is_uploaded` re-hashes (`5e398c1`) | FIXED |
| 2 | P1 | Un-uploaded slims can eat quota the next full checkpoint needs | `save_slim(reserve_bytes=…)` = latest full ckpt size, else model bytes ×3 (`5e398c1`); after R2: ×3.3 + 64 MiB margin when no full ckpt exists yet | R2: NOT FIXED (margin) → margin added after R2 |
| 3 | P1 | Sell opportunity / taken missing from training diag | Opportunity from filtered mask, accepted Sell after `env.step()` (`5e398c1`) | FIXED |
| 4 | P1 | Post-update KL forward still runs after stop signal | Skipped when lockstep `stopped_early` (`5e398c1`) | FIXED |
| 5 | P1 | `t_ddp_sync` includes local compute | Only distributed collectives timed; 0.0 single-process (`5e398c1`) | R2: NOT FIXED (`.item()` readback counted) → **disputed, not changed**, see below |
| 6 | P2 | Resume manifest filename can collide | → `docs/backlog.md` | — |
| 7 | P2 | NVML `foreign_pids`=0 when process query fails | → `docs/backlog.md` | — |

**Disputed P1 for Koro (R2 #5)**: Codex wants `bad_t`/`kl_t` creation and `.item()` excluded from `t_ddp_sync`. Author disagrees: on NCCL `all_reduce` is asynchronous and `.item()` is exactly where the host waits for the collective to complete (R1's own suggestion was "time the collective and its completion wait"); the 1-element tensor creation is microseconds. Telemetry-only, no correctness impact. Left as is; no Round 3 per the 2-round cap.

---

## Round 1 — raw output (verdict FIX-FIRST)

1. [P0] `src/autotavern_rl/checkpoint.py:117` — `save_slim()` 会覆盖同一步数的文件，而 `.uploaded` 只按文件名确认上传。回退到旧 full checkpoint 后重跑第 25 轮，会直接覆盖原来的 slim；如果旧版本已上传，新版本还会继承旧标记，之后被 `prune_slim()` 删除，远端却只有旧权重。建议让同一步数的文件不可覆盖，内容相同才允许幂等重试；上传确认绑定内容哈希，裁剪前核对哈希。

2. [P1] `src/autotavern_rl/ppo_train.py:1369` — 定期保存 slim 会消耗后续 full checkpoint 所需的配额。当前没有上传器，未上传的 slim 会持续累积；当剩余配额还能容纳一个 slim、但容纳不了下一个带优化器状态的 full 时，full 保存只打印错误，训练继续，故障后只能从更早的轮次恢复。建议保存 slim 前为下一次 full 的临时文件预留空间，余量不足时跳过 slim。

3. [P1] `src/autotavern_rl/episode_buffer.py:205` — 采样诊断只记录动作总数、Move 和 EndTurn，没有把可卖随从的机会或实际 Sell 传给 `TurnStatsAccumulator`。同一局面下，执行一次 Sell 和执行一次其他非 Move 动作，会向累加器提供相同的动作信息；跨 rank 合并也无法恢复卖出率。建议从该步的过滤后掩码记录 Sell 机会，并在 `env.step()` 后记录引擎接受的 Sell，覆盖“可卖未卖、卖出成功、卖出被拒”三种情况。

4. [P1] `src/autotavern_rl/ppo_train.py:658` — 收到停止信号后仍然对整个对齐批次重算 `kl_post_update`。如果首个 minibatch 前就收到信号，各 rank 仍要完成一次全量前向，调用方随后直接丢弃这些指标；作业可能在保存恢复点前被调度器终止。建议用已经跨 rank 同步的 `stopped_early` 统一跳过这次前向和配套 collective，优先进入保存流程。

5. [P1] `src/autotavern_rl/ppo_train.py:394` — `t_ddp_sync` 把本地优势归一化、解释方差计算、三次 NumPy 分桶和设备复制都计入同步时间。单进程没有跨 rank 通信，也会报告这段 `t_ddp_sync`；据此排查多卡瓶颈会误判。建议只在分布式分支中对 collective 及其完成等待计时，本地统计单独计时。

6. [P2] `src/autotavern_rl/ppo_train.py:848` — 恢复运行的 manifest 文件名只包含 `start_iter`。同一个 checkpoint 连续启动两次，第二次会再次写向同一路径，无法保证每次启动都有独立的来源记录。建议使用唯一启动编号或排他创建文件，并在 manifest 内容中保留 `start_iter`。

7. [P2] `src/autotavern_rl/resource_monitor.py:93` — NVML 进程查询失败时，`foreign_pids` 会保留初始值 `0`。在无权枚举 GPU 进程的节点上，整轮汇总会显示已确认没有外部进程。建议初始值用 `None`，仅在查询成功后写入计数；现有汇总逻辑已能忽略 `None`。

VERDICT: FIX-FIRST

---

## Round 2 — raw output (fix verification only)

#1 FIXED  
#2 NOT FIXED — src/autotavern_rl/ppo_train.py:1085 — 首次完整保存前，预留量只有模型张量字节数的三倍。Adam 的步数张量和序列化开销可能使完整检查点超过这个值。配额接近上限时，slim 仍可能保存成功，随后完整保存失败。  
#3 FIXED  
#4 FIXED  
#5 NOT FIXED — src/autotavern_rl/ppo_train.py:586 — 单进程计时已归零，但多进程计时仍包含 `bad_t` 的创建和 `bad_t.item()` 的读回。KL 分支也把这两项本地操作计入了 `t_ddp_sync`。

No new P0

VERDICT: FIX-FIRST
