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

## Stage 2A M4（Codex 审阅 2026-12-05，`docs/audits/2026-12-05_codex_stage2a_m4.md`）

- **[P2] 注入标记在确认招募阶段之前就记下**：`src/autotavern_rl/eval_r1.py` `_GameLoop._inject`。按学习者 `F_TURN` 变化触发注入，若某个非招募相位与随后的招募阶段共用同一 `F_TURN` 值，那一回合会漏注入。37.0.2 实测选英雄（回合 0）与第 1 回合的特征值不同，暂无触发路径。建议只在保存状态确认为 `Recruit` 时才更新已处理标记。
- **[P2] 存档缺 `next_eid` 时实体编号从 0 开始**：`src/autotavern_rl/opponent_library.py` `on_turn_start`。37.0.2 存档总有该字段。建议缺字段时拒绝注入并计入 `inject_fail`。
- **[P2] EndTurn 被拒时诊断会重复计数**：`src/autotavern_rl/eval_r1.py` 学习者在 `env.step` 之前就记 EndTurn 快照；若该动作被拒、下一步重试，同一回合计两次。建议先暂存快照，step 后确认未被拒再计入。
- **[P2] `--period` 改了仍标 `curve_source=37.2`**：`src/autotavern_rl/firestone_curves.py` CLI。建议 M4 只接受 `last-patch`，或从归档元数据确定版本。
- **[P2，Codex 记为 P1，作者有异议] 采样出牌的随机流按 chunk 播种**：`eval_r1.evaluate_r1` / `arena.play_tables` 用每个 chunk 第一局的种子初始化 Torch RNG。同一 chunk 大小下结果可完全复现（`r1_chunk`/`r3_chunk` 写进 summary 的 config，改了会被拒绝续跑），两个模型之间本来就不共享策略随机性，配对靠的是种子、座位和库席对手（已按局/回合/座位独立）。若以后需要"单独重跑某一局得到同样轨迹"，可改为每局（R3 每桌每席）独立的 Gumbel 噪声流。
- **[P2] 大库时库席抽样是线性扫描**：`src/autotavern_rl/opponent_library.py` `LibrarySeatController._pick` 每次对该回合全部条目算对数距离再排序。条目已按 `board_stats` 排好，可改为二分查找目标值、向两侧取最近 k 条。本机 400 局库（考试库每回合约 760 条）单次注入（7 席）约 6–11 ms；node01 用 2000 局库时每回合约 3,800 条，预计再增加约 10 ms/次。（作者自记，非 Codex 提出）
- **[P2] 缩放比例统计的测试偏弱**：`tests/test_eval_r1.py` 只断言比例在 [0, 1]。建议用两块不同分母、含一次回滚的已知计数，断言合并后的分子分母。（Codex 相对阶梯审阅）

## Stage 2B B2（Codex 审阅 2026-12-05，`docs/audits/2026-12-05_codex_stage2b_b2.md`）

- **[P2] `masked_kl_divergence` 三项独立 FP32 求和与截断**：`src/autotavern_rl/model.py` `EntityTransformerPolicy.masked_kl_divergence` 分别计算 245 项 `kl_total` 与各组 `kl_type` / `kl_target` 并各自 `clamp_min(0.0)`，FP32 舍入下三者满足 `< 1e-5` 数值恒等而非逐位相等。当前按计划单测 `atol=1e-5` 已验证；如后续需要严格逐位相等，可由 `kl_type + kl_target` 构造返回总值并保留直接 245 项 KL 做数值对照。

## GPU Dashboard 可视化（Codex 审阅 2026-12-05，`docs/audits/2026-12-05_codex_gpu_dashboard.md`）

- **[P2] 异构多卡主机上 CUDA 序号与 NVML 物理序号映射**：`src/autotavern_rl/resource_monitor.py` `resolve_rank_gpu_id`。当前按 `CUDA_VISIBLE_DEVICES` 整数列表与 `device.index` 映射，在同构 8× RTX 4090（node01）上与 NVML 物理索引一致；若未来迁移到异构卡且未设 `CUDA_DEVICE_ORDER=PCI_BUS_ID` 的机器，可用 `torch.cuda.get_device_properties(idx).uuid` 与 NVML UUID 精确匹配。
- **[P2] 新版静态 HTML 的 GPU 链接通过 `onclick` 透传 `?key=`**：`src/autotavern_rl/dashboard.py` `_render_gpu_monitor_section` / `render_dashboard_html`。右键新标签打开或禁 JS 时会丢 query string（接收端动态生成的链接与索引页已直接将 `?key=` 编入 `href`）；后续可在接收端伺服静态 HTML 时统一补写 `?key=`。
- **[P2] 旧 HTML 注入定位依赖字符串匹配**：`scripts/dashboard_receiver.py` `_inject_gpu_into_legacy_html`。当前匹配本项目标准模板的 `id="gpu-monitor-section"`、`</head>`、`<section class="grid">`；如需兼容自定义第三方模板，可改用 `html.parser` 定位。

## PFSP 与 R1/R2/R3 评估看板 + 并行分片评估（Codex 审阅 2026-12-05，`docs/audits/2026-12-05_codex_eval_dashboard.md`）

- **[P2] 首页 `_render_index` 仍会扫描各 run 的单项 `r1/r2/r3` JSON**：`scripts/dashboard_receiver.py` `_load_run_evals`。当 `summary.json` 已包含 `t3_s` 与 `r3_vs_l575` 时，首页快速摘要可增加 `summaries_only=True` 模式跳过单项文件读取以降低大量 run 时的 I/O。
- **[P2] PFSP 锚点图例默认标注 `vs init (L-600)`**：`src/autotavern_rl/dashboard.py` 与 `scripts/dashboard_receiver.py`。Stage 2B 锚点固定为 `L-600`；未来若用于不同初始权重（如 Stage 2C），可从 `manifest.json` 读取初始权重名，缺省退回 `vs init`。
- **[P2] 跨 worker 中途断点续跑测试覆盖**：`tests/test_eval_suite.py`。当前已验证已完成 checkpoint 在分片与单 worker 间配置兼容且不重跑；后续可补一条单 checkpoint 中途 SIGTERM 后由单 worker 接手续跑的用例。

## Side-Worker 队列实时看板（Codex 审阅 2026-12-06，`docs/audits/2026-12-06_codex_side_worker_dashboard.md`）

- **[P2] 复用同名 worker 时的并发事件顺序保护**：`scripts/dashboard_receiver.py` `POST /upload_worker`。当前在 `with lock:` 内记录 `received_at` 并原子写盘；若将来支持同会话名并发多实例或乱序重试，可引入 `(instance_id, seq)` 单调序号拒绝旧事件覆盖新状态。

## Stage 2C 自适应标定库与 2/2/1/3 训练（Codex 审阅 2026-12-06，`docs/audits/2026-12-06_codex_stage2c_adaptive_library.md`）

- **[P2] 外发产物中的来源文件名字段可能携带用户自命名标记**：`scripts/build_stage2c_library.py`（`source_ckpts`、`curve_anchor`）与 `src/autotavern_rl/ppo_train.py`（`library_name`、`curves_name`）。当前沿用全仓 `provenance.py`（`init_from_name` / `kl_anchor_ref_name`）的「仅保留 basename + SHA-256、绝不记录目录路径」规范；若未来向外部公开原始运行 manifest 且输入文件名可能含敏感词，可改为固定逻辑名 + SHA-256。

## Stage 2C 终局无引导 RL 动力学诊断（Codex `xhigh` 2026-12-07，`docs/audits/2026-12-07_codex_stage2c_rl_dynamics.md`）

- **[P2] `first_mb_ratio_max_err` 仅覆盖首 microbatch 且未跨 rank 取 MAX**：`src/autotavern_rl/ppo_train.py:536–546, 804–825`。建议在零更新边界覆盖每个 rank 的首个完整 optimizer minibatch 并做 `all_reduce(MAX)`。
- **[P2] `filter_cap_hits` 未拆分动作族且未记录全空 mask 恢复次数**：`src/autotavern_rl/action_filter.py:55–80, 120–149`。建议拆分 `Move / Freeze / Cancel` 分族触发计数与「过滤清空后恢复原 mask」次数。
- **[P2] `stats` 复制仅遍历 host 已有键**：`src/autotavern_rl/opponent_library.py:72–84`。source 独有 `stats` 键不会补入 host；后续扩充 37.2+ 库时建议按并集键复制并在审计中核验。

## Stage 3 M1a 卡牌规则文本向量与启动硬门禁（Codex 审阅 2026-12-07，`docs/audits/2026-12-07_codex_stage3_m1a_text_emb.md`）

- **[P2] 并发构建同名 `.npy` 可能交错覆盖 `.manifest.json`**：`src/autotavern_rl/card_text_emb.py::build_and_save_card_text_emb`。当前已改为从替换前临时文件计算 `file_sha256` 并原子替换两文件；若未来有多进程同时构建同一输出路径的需求，可加文件锁或改用不可变版本化文件名发布。

## Stage 3 M2 对手库、冻结考场与冲冠奖励（Codex 审阅 2026-12-08，`docs/audits/2026-12-08_codex_stage3_m2.md`）

- **[P2] `sample` 解码的跨分块逐局不变性**：`src/autotavern_rl/eval_r1.py:439`。Rust `LibrarySpec` 对手抽样现已通过 `Episode.index` 做到跨分块逐位一致（`greedy` 解码已单测验证 100% 一致），但 `sample` 解码仍沿用 Stage 2A（见上文 Stage 2A M4 条目）按当前块 `seeds[0]` 播种 Torch RNG 的机制；若未来需要 `sample` 也支持任意切块逐局同轨迹，可改为按 `(seed, turn, step)` 独立 Gumbel 采样流。

## Stage 3 Phase 2B 破局包（Codex 审阅 2026-12-09，`docs/audits/2026-12-09_codex_stage3_phase2b.md`）

- **[P2] 策略快照池默认过滤空场与缺失早回合向后兜底**：`src/autotavern_rl/rust_library.py` `compile_rust_library_spec`。与现有 `LibraryTurnIndex` 保持一致（同回合存在非空棋盘时过滤 `board_stats == 0`，且当 `snap_keys[0] > r_turn` 时兜底到最早可用回合）。若后续希望严格复现某策略在特定回合的空场率或禁止向前借用未来回合快照，可增加显式开关并在覆盖审计里逐回合列出兜底与空场占比。
