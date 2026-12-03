# autoHeartStoneTavern Phase 0 架构设计文档（v2.1 · 独立评审定稿）

> 状态：**已通过本机 `claude` CLI 独立盲审并完成 v2.1 修订，待 Koro 批准后进入 `writing-plans` 分步实现计划**
> 统一 Conda 环境名：`autoHeartStoneTavern`
> 本地工作目录：`d:\Gemini proejct\HeartStone`
> 训练服务器：`node01`（Ubuntu 22.04 LTS，8 × RTX 4090 48 GB，192 核 Xeon Platinum 8457C，503 GiB RAM）

---

## 1. 意图与核心原则

基于南京大学 MCG 团队开源的 `MCG-NJU/AutoTavern`（`TavernGym` 37.0.2 引擎与 `TavernBench` 评测集，论文 `arXiv:2610.33845`），复现并开源 18M `Entity Transformer + PPO` 酒馆战棋 AI 训练框架与权重，最终目标在 `node01` 冲刺 13,000～15,000 MMR。

**v2.1 核心收缩原则（吸收 Claude CLI 评审意见）**：
1. **质量优先、先稳后快**：Phase 0 聚焦 **Rung 0（工程/数值/PPO 正确性校验）+ Rung 1（纯同步 On-Policy 1v7 基线跑出稳定涨分）**，不再提前过度实现 Rung 2～3 的复杂机制（`bc_train`、`opponent_pool`、`KL Anchor`、`CUDA-Graph` 自博弈分桶仅保留干净接口，待 Rung 1 稳定后再分阶段落地与多种子 A/B 验证）。
2. **严格消除隐性 RL 与分布式 Bug**：杜绝跨迭代携带对局导致的 off-policy 陈旧偏差、杜绝 DDP 样本数/信号不同步引发的 NCCL 死锁、杜绝 rollout 与训练精度不一致污染 PPO ratio。
3. **实验室硬红线零遗漏**：全部缓存与运行文件收敛到 `$AUTOTAVERN_ROOT`、禁用 core dump（`ulimit -c 0`）、`taskset` 硬绑核、4090 NCCL P2P 上机预检、撞卡安全停机。

---

## 2. Phase 0 范围与验收边界

### 2.1 Phase 0 目标（Goals，聚焦 Rung 0～1）
1. **干净可复现的代码库**：在 `d:\Gemini proejct\HeartStone` 建仓，支持本地 Windows 调试与 `node01` Linux 多卡训练。
2. **对齐论文的 `Entity Transformer`**：动态调用 `taverngym.layout()` 构建 1 全局 + 56 实体静态张量、卡牌三合一表示（身份 Embedding + 静态特征 + 离线规则文本 Embedding）、Pointer Head（精确覆盖 245 动作）+ Value Head + 8 类 Placement Head；提供 `small`（~3～4M）与 `paper`（~18M，`d=384, L=8, H=8`）两档。
3. **严格 On-Policy、无死锁的同步多卡 DDP PPO 主线**：
   - 每轮用当前冻结策略打满指定数量完整对局（不跨轮携带未完对局），消除 off-policy 滞后与截断偏差；
   - 全流程统一精度路径（Rung 1 默认纯 `fp32`，显式配置并记录 `allow_tf32`），logits 与 logprob 强制 `fp32`；
   - 跨 rank `all_reduce(MIN)` 对齐样本数 + 全局跨卡优势归一化 + 固定同步点 `all_reduce(stop_flag)` 响应 `SIGUSR1`，彻底消灭 NCCL 死锁。
4. **`TavernBench` 桥接 Spike 与评测器**：先读取仓库 `results/eval/tavernagent/answers.jsonl` 与 `data/eval/states.jsonl.gz` 摸清官方口径，再实现 `eval_bench.py`（30 类带状态操作场景，已核实评估集 288 题 / 全集 720 题）及 200 局 1v7 脚本 Bot 对战统计，输出结构化 `metrics.jsonl`。
5. **实测工具与实验室硬防护**：
   - `setup_node01.sh`：无 `sudo` 隔离安装 + 全套环境变量缓存重定向 + `ulimit -c 0` + 2 卡 RTX 4090 NCCL `all_reduce` P2P 自检；
   - `bench_throughput.py`：实测单卡/多卡吞吐与 `fp32` vs `amp_bf16` / `compile` 数值一致性；
   - `lab_guard.py`：启动前挑空卡 + `taskset` 硬绑核（≤ 112 线程）+ 撞卡安全发 `SIGUSR1` 保存暂停（单阶段固定卡数，不中途扩缩）。

### 2.2 明确推迟到 Phase 1～2（Rung 2～3）的内容（Non-Goals）
- `bc_train.py`（零落盘流式 BC 预训练，Rung 2 做 3 种子 A/B 对照）
- `opponent_pool.py`（PFSP 历史快照对手池与多席位自博弈，Rung 3）
- 跨阶段 `KL Anchor`（单阶段无意义，Rung 3 跨阶段时启用）
- `amp_bf16` / `torch.compile` 默认开启（Rung 2 做 ≥ 3 种子数值与曲线对照达标后再开）
- 真实炉石客户端 `Power.log` 桥接与海外 2C2G 自动化调度器

### 2.3 反目标（Anti-Goals）
- 任何缓存、临时文件或 core dump 写入 `node01` 的 `/` 分区（已占 98%）；`runs/` 超过 15 GB 或挂载分区余量 < 20 GB。
- 与实验室他人进程共用同一张 GPU，或无视 `taskset` 占满 192 核 CPU。
- 任何反作弊规避代码或仓库泄密（本机路径、实验室 IP/主机名/用户名、密钥）。

---

## 3. 核心工程与算法细节（v2.1 修订要点）

### 3.1 同步 On-Policy 完整对局采集（`episode_buffer.py`）
- **为什么不用跨轮携带**：跨轮保留未完对局会使轨迹前半段由旧策略生成，破坏 `epochs=1` PPO 的 on-policy 假设并污染 `ratio` 与 `approx_kl`。
- **Rung 1 同步 On-Policy 机制**：
  - 每轮每个 rank 启动固定 `n_games` 局新对局（1v7 脚本 Bot），用当前冻结策略把所有对局完整打完至终局（或循环打满目标局数 `target_games_per_rank` 后将本批全部收尾打完），再统一对每局计算 `GAE(gamma=1.0, lam=0.995)` 与精确终局名次标签（`placement - 1`）。
  - 对极少数触发引擎 `stopped_reason` 强制结束的局（`placement == 0`），不静默吞掉：**记录触发比例 `truncated_game_rate` 进监控指标**，对该局做 $V(s_T)$ bootstrap 且仅屏蔽该异常局的 `Placement Head` 损失。
  - 若 Rung 2 想对比「跨轮携带」提速方案，必须独立作为 A/B 开关，并配套 `policy_version` 陈旧度监控、`max_policy_lag` 丢弃阈、重算当前网络 $V$、以及区分首 minibatch `staleness_kl`。

### 3.2 严格无死锁的 DDP 更新与信号同步（`ppo_train.py`）
1. **跨 rank 样本数对齐**：各 rank 本地算完 GAE 后，执行 `dist.all_reduce(local_len, op=MIN)` 得到公共长度 `common_len`，向下取整到 `micro_batch_size * grad_accum_steps` 的整数倍并截断尾部（不影响已算好的 GAE），保证所有 rank 执行**完全一致次数的反向与 `all_reduce`**。
2. **全局跨卡优势归一化**：在切分 micro-batch 之前，对所有 rank 合并后的完整全局 batch 计算 `adv_mean` 和 `adv_std`（通过 `all_reduce` 聚合一阶、二阶矩），绝不在单个 micro-batch 上局部归一化；梯度累积时 loss 严格按 `1 / grad_accum_steps` 缩放。
3. **Rollout 与训练数值同路径**：
   - Rollout 推理与 PPO 更新共享同一套精度配置（`fp32` / 可选 `amp_bf16`）与显式声明的 `allow_tf32` 标志；
   - logits 与 `log_prob` 强制在 `fp32` 计算；
   - 单元测试硬校验：同一批数据在首个 minibatch 更新前，**`max |ratio - 1.0| < 1e-4`**。
4. **`SIGUSR1` 锁步退出（杜绝死锁）**：
   - 信号处理器只置内存标志位 `stop_requested = True`；
   - 在每个固定同步点（每完成一个迭代，或在迭代内固定每 `M` 个 minibatch 边界）执行 `dist.all_reduce(stop_flag, op=MAX)`，全体 rank 一致决定保存断点并退出（退出耗时为 **≤ 1 个迭代或 ≤ 1 个 minibatch 边界**，而非不可控的任意步中断）；
   - **明确语义**：断点保存模型、优化器、各 rank RNG 与全局决策计数；重启恢复后直接开启全新对局，不序列化在途 Rust 对局状态（由 `test_smoke_pipeline` 显式覆盖验证）。
5. **全套核心 RL 诊断指标（强制写入 `metrics.jsonl`）**：
   - `avg_placement`、`top1_rate`、`top4_rate`、`truncated_game_rate`
   - `policy_loss`、`value_loss`、`placement_loss`、`placement_acc`
   - `explained_variance`（价值头拟合质量核心指标）、`entropy`、`clip_frac`、`approx_kl`、`grad_norm`、`decisions_per_sec`

### 3.3 观测切片、模型与 Pointer Head（`obs_adapter.py` & `model.py`）
- 调用 `taverngym.layout()` 动态切片为 `seq_len = 57`（1 Global + 7 Board + 10 Hand + 8 Shop + 16 Choice + 7 Opponents + 8 Trinkets）；
- 卡牌表示 = `IdentityEmb + Linear(StaticMeta) + Linear(FrozenRuleTextEmb)`（`bge-small-en-v1.5` 离线表 `< 5 MB`，无网可降级全零表）；
- Pre-LN Transformer Encoder（`paper`: `d=384, L=8, H=8` ~18M；`small`: `d=192, L=4, H=4` ~3～4M）；
- 245 动作 Pointer Head 精确对齐 `actions.rs`（全局 `0..7`、单实体 `8..45`、双线性 Play `46..125` / Magnetize `126..195` / Move `196..244`），掩码在 `fp32` 下施加 `-1e9`。

### 3.4 `node01` 环境隔离、硬件绑核与 NCCL 自检（`setup_node01.sh` & `lab_guard.py`）
- **单一根目录 `$AUTOTAVERN_ROOT` 完整缓存重定向**（绝不污染 `/`）：
  `CONDA_ENVS_PATH`、`CONDA_PKGS_DIRS`、`PIP_CACHE_DIR`、`RUSTUP_HOME`、`CARGO_HOME`、`CARGO_TARGET_DIR`、`TORCHINDUCTOR_CACHE_DIR`、`TRITON_CACHE_DIR`、`TORCH_HOME`、`HF_HOME`、`XDG_CACHE_HOME`、`PYTHONPYCACHEPREFIX`、`MPLCONFIGDIR`、`TMPDIR` 全部指向 `$AUTOTAVERN_ROOT/.cache/...`。
- **防 Core Dump 爆盘**：所有启动脚本首行执行 `ulimit -c 0`。
- **硬性 CPU/NUMA 绑核**：启动脚本强制校验 `n_gpus * threads_per_gpu <= 112`，并使用 `taskset -c` 按 NUMA 节点绑定物理核区间（配合 `OMP_NUM_THREADS` / `RAYON_NUM_THREADS`）。
- **RTX 4090 NCCL P2P 自检**：`setup_node01.sh` 跑 2 卡 `all_reduce` 探针，若消费级 4090 触发 P2P 卡死则自动记录并启用 `NCCL_P2P_DISABLE=1`，同时测出实测同步延迟。
- **跨平台测试**：本地 Windows 无 NCCL，多进程 DDP 单元测试使用 2 进程 CPU `gloo` 后端；数值容差测试分别在本机 RTX 5060 与 `node01` RTX 4090 独立运行验收。

### 3.5 `TavernBench` 评测器前置 Spike（`eval_bench.py`）
- 实现 `eval_bench.py` 前，先做 1 次快速 Spike：直接检查 `MCG-NJU/AutoTavern` 仓库内的 `tavernbench/results/eval/tavernagent/answers.jsonl` 与 `data/eval/states.jsonl.gz` 样例，确认论文 `TavernAgent` 在 30 类操作场景下每一类的精确输出映射口径后再编码，避免口径漂移导致分数无法与论文 91% / 63% 对比。

### 3.6 仓库目录布局（Phase 0 精简后）

```text
HeartStone/
├── pyproject.toml
├── configs/
│   ├── model_small.yaml            # ~3～4M 快速验证档
│   ├── model_paper.yaml            # ~18M 论文完整档
│   ├── ppo_rung1_baseline.yaml     # Rung 1 纯净 1v7 On-Policy FP32 基线
│   └── lab_guard.yaml              # 空卡校验、硬绑核、撞卡刹车与磁盘红线
├── src/autotavern_rl/
│   ├── obs_adapter.py
│   ├── card_text_emb.py
│   ├── model.py
│   ├── episode_buffer.py           # 同步 On-Policy 完整对局收集 + GAE
│   ├── env_runner.py               # BatchEnv 封装（留出多席位 Self-Play 扩展接口）
│   ├── ppo_train.py                # DDP PPO（样本对齐、全局优势归一化、锁步信号退出）
│   ├── checkpoint.py               # 原子落盘 + 滚动保留 2 份断点 + 15 GB 磁盘守卫
│   ├── eval_bench.py               # 基于 Spike 口径的 TavernBench + 200 局 Bot 评测
│   ├── bench_throughput.py         # 吞吐压测 + fp32/amp/compile 数值误差对比
│   └── lab_guard.py                # 固定卡数启动 + 撞卡锁步停机
├── scripts/
│   ├── setup_node01.sh             # 单一根目录隔离 + ulimit -c 0 + 4090 NCCL 自检
│   └── run_stage_tmux.sh           # taskset 硬绑核 + tmux 固定卡数启动
└── tests/
    ├── test_obs_adapter.py
    ├── test_model_and_mask.py      # 参数量、245 掩码零泄漏、首 minibatch ratio==1 (<1e-4)
    ├── test_ppo_toy_env.py         # 极简带掩码玩具环境 PPO 收敛正确性回归
    ├── test_episode_buffer_ddp.py  # 完整对局 GAE + CPU gloo 2 进程样本对齐/全局归一化/信号退出
    ├── test_checkpoint_guard.py    # 原子落盘、恢复重启（丢弃在途局）、15 GB 磁盘保护
    └── test_smoke_pipeline.py      # 端到端 Rung 1 基线冒烟
```

---

## 4. Phase 0 验收标准（含「真学得动」硬门槛）

1. **算法正确性硬门槛**：
   - `test_ppo_toy_env.py` 在带合法掩码的极简玩具环境上稳定收敛至近最优策略；
   - `test_model_and_mask.py` 证明非法动作概率恒为 0、首 minibatch `max |ratio - 1.0| < 1e-4`；
   - `test_episode_buffer_ddp.py`（Windows CPU `gloo` / Linux `nccl`）验证多 rank 不等长对局不死锁、全局优势归一化与 `SIGUSR1` 锁步退出正确。
2. **「真学得动」能力门槛（Rung 1 验证）**：
   - 在 `node01` 固定 1～2 卡上跑 `small` 档纯净 1v7 基线，短程训练内平均名次**显著优于随机合法基线（随机均值 4.5，验收线 ≤ 3.5）**，且 `explained_variance > 0`、`entropy` 平滑下降无塌缩、`placement_acc` 稳步上升。
3. **`TavernBench` 口径对齐**：完成 Spike 并跑通 `eval_bench.py` 输出合法 `answers.jsonl` + 官方 `tavernbench.score` 分数写入 `metrics.jsonl`。
4. **实验室安全与实测压测**：`node01` 在 `$AUTOTAVERN_ROOT` 下完成零 `/` 污染初始化、通过 2 卡 NCCL P2P 自检、通过 `bench_throughput.py` 输出真实吞吐，且 `runs/` 远低于 15 GB。
5. **后续 Rung 2 约定**：未来做 `amp_bf16` / `torch.compile` / `BC` 的 A/B 对照时，至少跑 **3 个独立随机种子** 并事先设定胜出阈值，统计意义上可复现才合入主线。
