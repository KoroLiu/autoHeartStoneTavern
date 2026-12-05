# Backlog（非阻塞项）

按 `docs/superpowers/plans/2026-12-05-stage2a-foundation-plan.md`「里程碑、审阅与合并」第 3 条：Codex 审阅中的 P2 与"假设性加固"记在这里，不阻塞合并。每条写来源、位置、问题、建议做法。

## Stage 2A M2（Codex 审阅 2026-12-05，`docs/audits/2026-12-05_codex_stage2a_m2.md`）

- **[P2] 恢复运行的 manifest 文件名可能重复**：`src/autotavern_rl/ppo_train.py` `_write_run_manifest`。同一个 checkpoint 连续恢复两次，`run_manifest_resume_iterNNNNNN.json` 会被第二次启动覆盖，丢掉第一次启动的溯源记录。建议文件名加唯一启动编号（时间戳或排他创建 `O_EXCL` 递增序号），内容里保留 `start_iter`。
- **[P2] NVML 进程查询失败时 `foreign_pids` 显示 0**：`src/autotavern_rl/resource_monitor.py` `_query_gpus_nvml`。无权枚举 GPU 进程的节点上会误显示"确认没有外部进程"。建议初始值用 `None`，只在 `nvmlDeviceGetComputeRunningProcesses` 成功后写计数（`window_summary` 已忽略 `None`）。
