# Backlog（非阻塞项）

按 `docs/superpowers/plans/2026-12-05-stage2a-foundation-plan.md`「里程碑、审阅与合并」第 3 条：Codex 审阅中的 P2 与"假设性加固"记在这里，不阻塞合并。每条写来源、位置、问题、建议做法。

## Stage 2A M2（Codex 审阅 2026-12-05，`docs/audits/2026-12-05_codex_stage2a_m2.md`）

- **[P2] 恢复运行的 manifest 文件名可能重复**：`src/autotavern_rl/ppo_train.py` `_write_run_manifest`。同一个 checkpoint 连续恢复两次，`run_manifest_resume_iterNNNNNN.json` 会被第二次启动覆盖，丢掉第一次启动的溯源记录。建议文件名加唯一启动编号（时间戳或排他创建 `O_EXCL` 递增序号），内容里保留 `start_iter`。
- **[P2] NVML 进程查询失败时 `foreign_pids` 显示 0**：`src/autotavern_rl/resource_monitor.py` `_query_gpus_nvml`。无权枚举 GPU 进程的节点上会误显示"确认没有外部进程"。建议初始值用 `None`，只在 `nvmlDeviceGetComputeRunningProcesses` 成功后写计数（`window_summary` 已忽略 `None`）。

## Stage 2A M3（Codex 审阅 2026-12-05，`docs/audits/2026-12-05_codex_stage2a_m3.md`）

- **[P2] 主训练 `--wait-idle` 的默认轮询从 60 秒变为 30 秒**：`src/autotavern_rl/lab_guard.py` `resolve_wait_settings`。这是计划 Task 14 明确要求的（`--wait-poll-s` 默认读 `idle_poll_s`），撞卡策略没变（`yield_on_collision: false`，只告警）。已有启动命令要保持 60 秒，就显式加 `--wait-poll-s 60`。记在这里备查，不改。
- **[P2] 接收端单块上限与协议不一致**：`scripts/dashboard_receiver.py` `/upload_chunk` 沿用 10 MiB 请求体上限，协议写的是 8 MiB；`/upload_commit` 也会读入无用正文。建议 `/upload_chunk` 单设 8 MiB 上限，`/upload_commit` 要求正文为空，并在读取前就拒绝超限请求。
- **[P2] 文件名正则接受末尾换行**：`dashboard_receiver.py`、`artifact_sync.py`、`pull_vps_data.py` 用 `re.match` 配 `$`，`"x\n"` 能通过。这不构成路径穿越，但会产生难以下载的文件名。建议三处统一改为 `fullmatch()`。
- **[P2] 上传状态查询会让锁表无限增长**：`dashboard_receiver.py` `file_locks`。持有上传令牌的客户端反复查询新文件名时，每个文件名都会留下一条锁。建议改成固定数量的分片锁，或在无人持有时回收条目。
- **[P2] 主训练启动不读副任务的 GPU 认领目录**：`lab_guard.launch_guarded_stage`。副任务刚认领、但进程还没出现在 nvidia-smi 上的卡，主训练 `--wait-idle` 有可能选中（之后只会撞卡告警）。为保持主训练行为不变，这次没有改。建议 2B 让主训练选卡时也跳过 `side_workers/.claims` 里登记的卡。（作者自记，非 Codex 提出）
