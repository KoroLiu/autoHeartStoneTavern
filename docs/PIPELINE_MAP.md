# `autoHeartStoneTavern` 全局模块总控与排错地图（Pipeline Map）

> **这份文档干什么用**：一页看清整个炉石战棋 AI 项目的**数据流全貌、每个代码模块与脚本负责什么、以及「训练/评估/显卡/掉点出问题去哪查」**。
> **看当前怎么训、历史所有模型档案、大步骤决策链、论文对比与参数指标人话词典**：请看姐妹篇 [docs/MODEL_AND_TRAINING_GUIDE.md](MODEL_AND_TRAINING_GUIDE.md)。
> **看实时交接快照与最新进度**：看 [docs/HANDOFF.md](HANDOFF.md)；**看完整科研数据原账**：看 [docs/EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)。
> *(最后更新：2026-12-08 · Patch 37.2 / S3-M3b 9 小时档已起跑)*

---

## 一、全链路工作流程图（一眼看清一局训练和考试怎么跑）

```mermaid
flowchart TD
    SIM["1. 37.2 Rust 高速模拟器<br/>PrentendYan/taverngym-37.2 + env_runner.py<br/>4,287 张卡 · 时空扭曲 · Resilient · Mission"] --> ENC
    EMB["1b. 离线卡牌规则文本向量<br/>build_card_text_emb.py + card_text_emb.py<br/>BGE-small 384 维 · 100% 覆盖硬门禁"] --> MODEL

    ENC["2. 观测编码与零拷贝读取<br/>obs_adapter.py · observe_into()<br/>3,227 浮点特征 + 124 张实体卡"] --> MODEL

    MODEL["3. 18M 实体 Transformer 策略网<br/>model.py · EntityTransformerPolicy<br/>14 类分解动作头 + 价值头 V + 8 类辅助名次头"] --> AF

    AF["4. 合法动作防刷屏过滤器<br/>action_filter.py · ActionFilter<br/>move_cap=6 · no_refreeze · cancel_cap=2"] --> COL

    LIB["4b. 陪练对手源（按阶段切换）<br/>S3-M3a: 4v4 傻瓜机器人热身<br/>S3-M3b: rust_library.py 1v7 Rust 分级强敌库<br/>Phase 2+: 新轨迹强库 + opponent_pool.py PFSP 自博弈"] --> COL

    COL["5. 固定步长大并发采样器<br/>episode_buffer.py · FixedStepRolloutCollector<br/>4×4090 · 每卡 256 局 × 256 步 = 26.2 万决策/轮"] --> REW

    REW["6. 终局名次奖励塑形与 GAE<br/>placement_reward.py · first_place_mild<br/>平滑退火至冲冠奖励 · gamma=1.0 · lambda=0.995"] --> PPO

    PPO["7. 4 卡 DDP PPO 梯度更新与单卡拖尾监控<br/>ppo_train.py · TF32 · micro_batch=2048<br/>零拷贝 keep_idx · KL 熔断 · 每卡分阶段耗时"] --> CKPT

    GUARD["7b. 实验室多卡安全守卫<br/>lab_guard.py + watchdog.py + resource_monitor.py<br/>等空闲卡 · 撞卡礼让 · 15GB 磁盘保护 · 死人开关"] -. "全程托管" .-> PPO

    CKPT["8. 里程碑轻量权重落盘<br/>checkpoint.py<br/>每 50 轮 slim 权重约 76 MB · 完整续训档 2 份"] --> EVAL
    CKPT -. "自动增量回传" .-> VPS

    EVAL["9. 冻结三尺外考（Plan B 四卡分片）<br/>eval_suite.py + eval_r1.py + eval_bench.py + arena.py<br/>R1 37.2 T0～T5 · R2 288 题 · R3 同桌 OpenSkill"] --> VPS

    VPS["10. 私有 VPS 实时看板与本地拉取<br/>dashboard.py + artifact_sync.py + pull_vps_data.py<br/>实时曲线 · 资源波形 · 增量校验归档"]
```

---

## 二、全部核心模块与工具脚本总表

### A. 核心源码模块（`src/autotavern_rl/`，共 26 个文件）

| 所属环节 | 模块文件 | 一句话职责（干什么的） | 关键特性 / 不可破底线 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| **引擎与特征** | `env_runner.py` | 封装 Rust `taverngym` 环境启动、版本探针与 `preset="37.2"` 参数组装 | 识别 37.2 统一走 `taverngym_capabilities()`，强制校验 `supports_preset_37_2` | ✅ 现役 |
| **引擎与特征** | `obs_adapter.py` | 把模拟器原始数组打包成神经网络吃的实体张量与掩码 | 兼容 `OBS_FLOATS=3227`、`OBS_CARDS=124`、`N_ACTIONS=245` | ✅ 现役 |
| **引擎与特征** | `card_text_emb.py` | 加载离线生成的卡牌规则文本向量 `card_text_emb_37_2.npy` 并做严格清单校验 | 启动硬校验 `nonzero_rows / total >= 90%` 与 SHA-256，杜绝再次“文盲全 0” | ✅ 现役 |
| **策略与动作** | `model.py` | 18M `EntityTransformerPolicy`（8 层、8 头、宽 384）及 3M 小模型 | **14 类分解动作头**（治好 42 个 Move 淹没升本/买牌的偏置）+ 价值头 + 8 类名次辅助头 | ✅ 现役 |
| **策略与动作** | `action_filter.py` | 回合内去噪过滤器，拦截无意义换位、反复解冻和连续取消 | `move_cap=6, no_refreeze=True, cancel_cap=2`；训练和外考必须一致，且 `record()` 必须在 `env.step()` 成功后再调 | ✅ 现役 |
| **采样与陪练** | `episode_buffer.py` | 两大采样器：旧版整局等待 + Stage 3 **固定步长高并发采样器**（`FixedStepRolloutCollector`） | 含 3 道防死循环保险丝；推进 `Episode.index` 防重抽旧对手；支持多席 4v4 热身与 1v7 对手库 | ✅ 现役 |
| **采样与陪练** | `rust_library.py` | 把训练/考场对手池编译成 37.2 **Rust 原生 `LibrarySpec`** | 零 Python JSON 往返开销；支持多档混合 `rung_mix`、16～20 回合外推、每卡独立 `run_seed` | ✅ 现役 |
| **采样与陪练** | `opponent_library.py` | 37.0.2 时代 Python 侧对手库加载、身材倍率缩放与 `stats` 隐藏计数管理 | 现保留给曲线插值、倍率缩放和 37.0.2 向后兼容 | ✅ 兼容复用 |
| **采样与陪练** | `opponent_pool.py` | 历史快照对手池（PFSP 优先挑难缠旧自己同桌陪练）+ `bf16` 快照推理加速 | Stage 2B/2C 已实战验证；Stage 3 Phase 2 将重新启用与新库混编 | ✅ 现役待启 |
| **采样与陪练** | `firestone_curves.py` | 读取/校准每回合战力曲线（引擎机器人相对倍率 `T1～T5` 与 Firestone 诊断曲线） | 37.2 锁定严格单调 `1.0 / 1.5 / 2.25 / 3.375 / 5.0625` 阶梯 | ✅ 现役 |
| **训练核心** | `ppo_train.py` | 4 卡 DDP 主训练循环：采集、GAE、优势全局归一化、PPO 裁剪更新、KL 锚点、单卡耗时细账 | 锁定 `TF32 + micro_batch=2048`；PR #49 新增零拷贝 `keep_idx` 与 9 项分阶段每卡耗时监控 | ✅ 现役 |
| **训练核心** | `placement_reward.py` | 终局 1～8 名非线性奖励表（`linear` / `first_place_mild` / `first_place_aggressive`）与按决策数平滑退火 | 自动标准化至均值 0、标准差 `0.654654`（保持价值头刻度不变）；仅靠 `total_decisions` 决定 `alpha` 保续训一致 | ✅ 现役 |
| **训练核心** | `checkpoint.py` | 完整续训档（`~215 MB`）与轻量推理档 `slim_step_*.pt`（`~76 MB`）滚动清理与磁盘配额护栏 | 严控 `runs/ <= 15 GB`、分区剩余 `>= 20 GB` | ✅ 现役 |
| **训练核心** | `diagnose.py` | 采样对局并统计每回合酒馆等级、场面攻血、剩余金币、卖怪率、Move 撤销次数 | 专门用来监测模型有没有真正学会 4～6 本后期成长 | ✅ 现役 |
| **训练核心** | `bench_throughput.py` | 多卡吞吐与数值精度压测核心（比较 `FP32` / `TF32` / `BF16`、并发局数与微批大小） | S3-M1b 用来锁定 4×4090 `3.00×` 甜点档 | ✅ 现役 |
| **评估三把尺** | `eval_suite.py` | 统一外考总调度器：串行/分片跑 `R1 + R2 + R3`，支持 `--watch` 监听、`--shard-total 4` 4 卡并行与断点续考 | Stage 3 **Plan B 提速规范**的直接执行入口，自动防重考与防配置漂移 | ✅ 现役 |
| **评估三把尺** | `eval_r1.py` | **第一把尺 `R1`**：冻结分层对手库考场（`T0～T5` × `sample/greedy`） | 37.2 自动走 Rust 后端；通过反算 `Episode.index` 锁死任意分块下同种子逐位一致 | ✅ 现役 |
| **评估三把尺** | `eval_bench.py` | **第二把尺 `R2`**：原论文 288 题 `TavernBench`（策略题 80 + 价值排序题 152 + 战斗题 56） | 37.2 下用 `adopt_card_table` 零回退全载入，作跨补丁战略体检 | ✅ 现役 |
| **评估三把尺** | `arena.py` | **第三把尺 `R3`**：多版本历史权重同桌 8 人互打，输出 `OpenSkill` 排名与保守分 `μ − 3σ` | 37.2 与 37.0.2 参照池严格隔离（卡池数 `4288` vs `3984`） | ✅ 现役 |
| **评估三把尺** | `stats.py` | 成对 Bootstrap 95% 置信区间、Wilson 区间与精确 McNemar 检验 | 杜绝凭单次波动下结论，所有 A/B 验收统一走同种子配对检验 | ✅ 现役 |
| **运维与监控** | `lab_guard.py` | 实验室共享 8 卡机器安全启动器：等空闲卡、高编号优先挑卡、撞卡礼让、CPU 绑核、OMP/RAYON 解耦 | 严守单用户最多 4 卡、副任务自动给同门让卡、支持 `--omp-threads-per-gpu` | ✅ 现役 |
| **运维与监控** | `watchdog.py` | 训练死人开关（超时无进展或磁盘超限发告警与安全存档退出） | 防夜间训练静默卡死白烧电 | ✅ 现役 |
| **运维与监控** | `resource_monitor.py` | 每 10 秒采样 4 张 GPU 利用率、功耗、显存与 CPU/内存写入 `resources.jsonl` | 定位 GPU 7 偶发拖尾与显存锯齿的关键仪表 | ✅ 现役 |
| **运维与监控** | `dashboard.py` | 生成静态 HTML 进度页与带中文引导卡（`task_brief`）的状态上报 | 支持 Stage 3 37.2 看板渲染与 `T0～T5` 曲线 | ✅ 现役 |
| **运维与监控** | `artifact_sync.py` | 分块带 SHA-256 校验把权重、指标、外考明细增量推送到私有 VPS | 断点续传、零损坏 | ✅ 现役 |
| **运维与监控** | `provenance.py` | 为每次训练与外考自动生成 `run_manifest.json` 血统清单（代码 commit、模拟器哈希、向量哈希、配置快照） | A/B 单变量对齐核查的铁证 | ✅ 现役 |

### B. 工具与运维脚本（`scripts/`，共 15 个文件）

| 脚本 | 干什么用 | 常用时机 |
| :--- | :--- | :--- |
| `verify_engine_37_2.py` | 一键体检 37.2 引擎（时空扭曲/Resilient/Mission/`observe_into` 逐位一致/Rust 库多线程一致） | 换机器或更新模拟器后必跑 |
| `build_card_text_emb.py` | 用 `BAAI/bge-small-en-v1.5` 离线编码 4,287 张 37.2 卡牌规则文本生成 `.npy` + `.manifest.json` | 补丁升级换卡池时跑一次 |
| `build_stage3_library.py` | 跑 37.2 引擎生成无泄露 `train`（1,600 种子）/ `exam`（400 种子）对手库与 `T1～T5` 相对曲线 | 构建或升级 37.2 对手库时 |
| `bench_stage3_throughput.py` | 4 卡实测 `FP32` / `TF32` / `BF16` × 并发局数 × 微批大小吞吐与数值门禁 | 调整并发或精度档位前 |
| `pull_vps_data.py` | 从私有 VPS 增量拉取 `metrics / evals / manifest / resources / ckpt` 到本机 | 每次训练中巡检或收官验收 |
| `dashboard_receiver.py` | 跑在私有 VPS 上的只读接收与网页看板服务 | VPS 侧热更看板时 |
| `run_side_worker.sh` | 包装 `lab_guard --side-worker` 在空闲卡上抢占式跑外考/建库（严禁内联 `&&`/`|`） | 跑副任务外考 |
| `setup_node01.sh` / `run_stage_tmux.sh` | `node01` 早期环境初始化与 tmux 启动模板（注：37.2 需显式调 `autoHeartStoneTavern372` Python） | 运维参考 |
| `audit_library.py` | 核验对手库零泄露、隐藏 `stats` 往返完整性与每回合多样性 `Neff` | 新建对手库上线前必查 |
| `diagnose_r2.py` / `diagnose_move_undo.py` / `profile_iter.py` / `bench_precision.py` / `build_stage2c_library.py` | 37.0.2 阶段专项诊断、性能剖析、精度压测与旧建库工具（已归档保留复现） | 按需复用 |

---

## 三、「哪块出问题去哪块查/改」故障速查诊断表

| 你看到的现象 / 异常 | 第一嫌疑环节 | 去哪查 / 怎么治 |
| :--- | :--- | :--- |
| **某张卡利用率突然掉到 `<10%`，其他 3 张卡 100% 空等** | DDP 单卡拖尾（主机调度/内存回收/打包慢） | 先看 `run_dir/rank_topology.json` 和 `metrics.jsonl` 中 PR #49 新增的 9 项分阶段耗时（`t_rollout_wall / t_batch_pack / t_diag_summary / t_update_wall`），锁定慢在哪个阶段后，再按需用 `--omp-threads-per-gpu 2` 做单因素对照 |
| **训练启动直接报错退出，提示 `text_emb` 覆盖率不足** | 卡牌规则文本向量缺失或与 37.2 卡表哈希不匹配 | 检查 `--text-emb-cache` 是否指向 `card_text_emb_37_2.npy` 且同目录存在 `.manifest.json`；重生成用 `scripts/build_card_text_emb.py`（遇代理下载报错加 `HF_HUB_DISABLE_XET=1`） |
| **模型从 0 直接打 1v7 强敌库，全程拿第 8 名、`EV < 0`** | 冷启动奖励饥饿（前期一局都赢不了，毫无梯度信号） | **严禁从随机权重直进 1v7 强库**；必须先跑 4v4 混合热身（`ppo_stage3_m3a_warmup_paper18m.yaml`），再用 `--init-from` 接力进 1v7 库 |
| **外考或训练出现 `rust_lib_errors > 0` 或饰品/奥秘丢弃** | 对手库格式与当前 37.2 引擎不匹配或用了非法卡片 ID | 用 `scripts/verify_engine_37_2.py` 和 `scripts/audit_library.py` 检查；绝不把含未知 ID 的外部实战回放硬塞进 Rust 库 |
| **模型满场不停换位（Move 刷屏）或解冻再冻死循环** | 动作空间未启用分解头或 `ActionFilter` 未对齐 | 检查模型配置 `factored: true`、`move_cap: 6`、`no_refreeze: true`、`cancel_cap: 2`，确认 `record()` 在 `env.step()` 接受动作后调用 |
| **首小批比率误差 `first_mb_ratio_max_err > 1e-4`** | 采样与更新掩码不一致，或误开了未校准的低精度 | 确认 `RolloutBatch` 保存的是过滤后掩码；主线默认锁 `precision: fp32, allow_tf32: true`（实测 `~1e-6`） |
| **训练中出现 `kl_aborted > 0` 触发熔断** | 学习率偏大或梯度尖峰 | 确认 `grad_norm_clip: 0.5` 和 `lr_warmup_iters: 10` 已开启；偶发 1～2 次熔断会自动跳过坏步保护权重 |
| **`v_vs_aux_reward_mae` 在固定步长下停在 `0.30～0.36`** | 固定 256 步截断下 `aux_head` 只看短局导致的正常偏置 | 先对比 `EV`（解释方差 `> 0.70` 即健康）与 `linear` 对照基线，不要误判成冲冠奖励训歪 |
| **多点外考跑 3～4 小时太慢** | 误用了单卡 `chunk=64` 串行全考 | 按 **Plan B v2 规范**：过程点用 4 卡 `--shard-total 4 --r1-tiers T0,T2,T3,T4 --decoding sample --r1-chunk 128 --r2 network`（20 分钟出完整 R1+R2 曲线）；仅终局冠军跑全量 `T0～T5 + sample,greedy + R2` |
| **启动前被 `DiskGuardError` 拦截** | `node01` 的 `$AUTOTAVERN_ROOT/runs/` 接近 `15 GB` 红线 | `du -sh $AUTOTAVERN_ROOT/runs`，清理已完成旧实验的中间完整 checkpoint，保留里程碑 `slim_step_*.pt`（已同步 VPS 的可放心清本地冗余） |
| **新买/换卡后环境识别不到 37.2 规则** | 忘了显式传 `preset="37.2"` | `taverngym.game_version()` 仍返回旧串，代码里必须通过 `build_env_config(preset="37.2")` 显式开启 |
| **`run_side_worker.sh` 报错退出** | 命令串里直接写了 `&&`、`;` 或 `|` | `lab_guard --side-worker` 走 `shell=False`，多步任务必须先写独立脚本再传路径 |

---

## 四、常用命令一键速查

### 本机（Windows · conda 环境 `autoHeartStoneTavern372`）

```powershell
# 1. 全仓自动化测试（改完代码提 PR 前必跑）
$env:PYTHONPATH = "<repo>\src"
python -m pytest -q

# 2. 37.2 模拟器一键体检
$env:PYTHONPATH = "<repo>\src"
python scripts/verify_engine_37_2.py

# 3. 从 VPS 查进度 & 增量拉取训练和外考数据（自动读 .env.vps.local）
python scripts/pull_vps_data.py --list
python scripts/pull_vps_data.py --run s3_m3b_main_paper18m --what metrics,evals,manifest,resources --out-dir <本地归档目录>
```

### `node01`（4 × RTX 4090 48 GB · 环境 `$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern372`）

```bash
# 0. 加载节点变量并同步最新 main（直连超时走 ghfast.top 镜像）
source $AUTOTAVERN_ROOT/env_node01.sh
git pull --ff-only origin main

# 1. 启动 9 小时档 S3-M3b 正式长训（支持自动排队、撞卡礼让、断点续训加 --resume）
$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern372/bin/python -m autotavern_rl.lab_guard \
  --n-gpus 4 --wait-idle \
  --model-cfg configs/model_paper.yaml \
  --train-cfg configs/ppo_stage3_main_paper18m.yaml \
  --run-dir $AUTOTAVERN_ROOT/runs/s3_m3b_main_paper18m \
  --guard-cfg configs/lab_guard.yaml \
  --init-from $AUTOTAVERN_ROOT/runs/s3_m3a_warmup_paper18m/checkpoints/slim_step_00000200.pt \
  --library $AUTOTAVERN_ROOT/data/stage3_lib_37_2/s3_train_37_2.jsonl.gz \
  --curves $AUTOTAVERN_ROOT/data/stage3_lib_37_2/curves_37_2_bot_relative.json \
  --text-emb-cache $AUTOTAVERN_ROOT/data/card_text_emb_37_2.npy

# 2. 跑完后 Plan B v2 四卡分片追考过程曲线点（4 个终端分别传 --shard-index 0/1/2/3；默认带 --r2 network 保曲线完整）
$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern372/bin/python -m autotavern_rl.eval_suite \
  --watch $AUTOTAVERN_ROOT/runs/s3_m3b_main_paper18m/checkpoints --every-slim \
  --step-stride 200 --shard-total 4 --shard-index 0 --max-polls 1 \
  --name s3_m3b_main_paper18m --out $AUTOTAVERN_ROOT/runs/s3_m3b_main_paper18m/evals \
  --seedset accept --env-preset 37.2 --r1-backend rust \
  --r1-tiers T0,T2,T3,T4 --r1-games 256 --r1-chunk 128 --decoding sample --r2 network \
  --library $AUTOTAVERN_ROOT/data/stage3_lib_37_2/s3_exam_37_2.jsonl.gz \
  --curves $AUTOTAVERN_ROOT/data/stage3_lib_37_2/curves_37_2_bot_relative.json \
  --push-run s3_m3b_main_paper18m

# 2b. 若已有过程快考存档漏跑 R2，单卡加 --allow-add-subtasks 约 2 分钟补齐全部中间点 R2（自动跳过已完 R1）
$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern372/bin/python -m autotavern_rl.eval_suite \
  --watch $AUTOTAVERN_ROOT/runs/s3_m3b_main_paper18m/checkpoints --every-slim \
  --step-stride 200 --max-polls 1 --allow-add-subtasks \
  --name s3_m3b_main_paper18m --out $AUTOTAVERN_ROOT/runs/s3_m3b_main_paper18m/evals \
  --seedset accept --env-preset 37.2 --r1-backend rust \
  --r1-tiers T0,T2,T3,T4 --r1-games 256 --r1-chunk 128 --decoding sample --r2 network \
  --library $AUTOTAVERN_ROOT/data/stage3_lib_37_2/s3_exam_37_2.jsonl.gz \
  --curves $AUTOTAVERN_ROOT/data/stage3_lib_37_2/curves_37_2_bot_relative.json \
  --push-run s3_m3b_main_paper18m

# 3. 终局/冠军候选权重跑全量成绩单（T0～T5 × sample,greedy + 288 题 R2）
$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern372/bin/python -m autotavern_rl.eval_suite \
  --ckpt $AUTOTAVERN_ROOT/runs/s3_m3b_main_paper18m/checkpoints/slim_step_00001300.pt \
  --name s3_m3b_main_paper18m_step00001300 --out $AUTOTAVERN_ROOT/runs/s3_m3b_main_paper18m/evals \
  --seedset accept --env-preset 37.2 --r1-backend rust \
  --r1-tiers T0,T1,T2,T3,T4,T5 --r1-games 256 --r1-chunk 128 --decoding sample,greedy --r2 network \
  --library $AUTOTAVERN_ROOT/data/stage3_lib_37_2/s3_exam_37_2.jsonl.gz \
  --curves $AUTOTAVERN_ROOT/data/stage3_lib_37_2/curves_37_2_bot_relative.json \
  --push-run s3_m3b_main_paper18m
```
