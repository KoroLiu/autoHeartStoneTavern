# 交接文档（任何 Agent 接手开发前先读）

> 每完成一个里程碑更新本文件。最后更新：2026-12-07（Stage 2D 机制 A 双解码 128 对离线诊断与双盲复核否决机制 A 训练并归档；Stage 2D 机制 B 固定混合难度桌 `75% T3.25 + 25% T3.75` vs `100% T3.25` 双臂代码与配置就绪）。
> 读完本文件后，再读 `AGENTS.md`、当前阶段的设计文档和计划（见第 2 节）。

---

## 1. 现在做到哪了

**总目标**：开源一个酒馆战棋 AI，强度最终达到真人天梯 13,000～15,000 MMR。

| 阶段 | 内容 | 状态 |
|---|---|---|
| Stage 1 | 18M 模型在 4v4 mixed bots 里热身（`paper18m_stage1`） | 完成。结论见 `docs/EXPERIMENT_LOG.md` 与 `docs/audits/2026-12-04_codex_stage1_rl_dynamics.md` |
| Stage 2A | 地基：三把尺子、全量监控、数据回传、4 卡调度、基线复评、耗时剖析 | **已完成**（M1～M5 全通，基线与剖析见 `docs/EXPERIMENT_LOG.md` §5 与 `results/stage2a_baselines/`） |
| Stage 2 设计轮 | Codex（`xhigh`）根据 2A 基线与剖析设计 2B/2C 训练机制，Koro 拍板 | **已完成**（原文见 `docs/audits/2026-12-05_codex_stage2b_research_design.md`，设计文档 §5.5 已升至 `v2`） |
| **Stage 2B** | 精度与诊断前置 → `--init-from L-600` + KL Anchor + PFSP `2/4/2/0` 主线训练（800 轮）+ 副卡消融与对照 | **全部完成并闭环归档**（`docs/EXPERIMENT_LOG.md` §7、§8.3、`results/stage2b_controls/controls_summary.json`、`docs/audits/2026-12-07_cross_model_stage2b_controls.md`；两组 18M 对照 `step 100` 外考与 3 路配对统计已完成） |
| **Stage 2C** | 校准训练库（`R2C`：`stats` 往返 + 策略轨迹补强）+ `2/2/1/3` 自适应难度控制器 + `grad_norm_clip=0.5` + 后期余弦 LR 衰减 | **已完成并归档**（`docs/EXPERIMENT_LOG.md` §8、`results/stage2c_run1/`、`results/stage2c_audit/`）：`step 800` R1 T3 **`2.35/2.23`**、T4 **`5.25/5.09`**、R2 Decision **`37.5%`**（全项目新高）、R3 **`+16.01`**，全程 0 NaN / 0 KL abort / 0 inject_fail；Codex `xhigh` 无引导诊断见 `docs/audits/2026-12-07_codex_stage2c_rl_dynamics.md` |
| **Stage 2D / Stage 3** | 机制 A 128 对离线诊断已证伪并跳过（`docs/EXPERIMENT_LOG.md` §8.4）；当前收官 37.0.2 实验：**Stage 2D 机制 B 双臂 100 轮**（`75% T3.25 + 25% T3.75` vs `100% T3.25`），跑完即全面转入 Stage 3（37.2 Season 15 模拟器迁移） | **Stage 2D 机制 B 代码与双臂配置就绪，待合入并在 node01 启动双臂 100 轮训练** |

**Stage 2A 里程碑**（计划：`docs/superpowers/plans/2026-12-05-stage2a-foundation-plan.md`）

| 里程碑 | 任务 | 状态 |
|---|---|---|
| M1 | 溯源清单、统计工具、R2 拆分 TavernBench、逐回合诊断 | 已合并（PR #10） |
| M2 | 训练核心修正、监控字段、资源采样、精简 checkpoint | 已合并（PR #12），node01 20 轮试跑通过 |
| M3 | VPS 分块上传与增量拉取、4 卡调度与副任务 | 已合并（PR #13），VPS 接收端已部署，旧 checkpoint 已全部上传并核对 sha256 |
| M4 | 对手库（R1-v0 相对阶梯）、R1 评估、R3 版本互打、评估套件 | 已合并（PR #14）；node01 已生成 R1-v0 库（`$AUTOTAVERN_ROOT/data/r1v0/`）与 R3 留出参照池（`$AUTOTAVERN_ROOT/data/r3_pool/`）；L-600 三把尺子 smoke 全通 |
| **M5** | 耗时剖析、node01 手册、4 个基线 checkpoint 的正式复评 | **已完成**（PR #17 已合，node01 全量复评与 2 卡剖析全部跑完，小汇总已入库 `results/stage2a_baselines/`，R2 零偏差验证通过） |

**Stage 2B 里程碑**（计划：`docs/superpowers/plans/2026-12-05-stage2b-training-plan.md`）

| 里程碑 | 任务 | 状态 |
|---|---|---|
| B1 | R1 `move_undo`/`sell_rate` 诊断 + R2 双读数；`model.py` FP32 head 隔离 + 18M 精度四格基准；`max_aligned_decisions_per_iter` 与 `SEEDSET_FINAL` | **已完成**（PR #20 已合；node01 实测归档于 `results/stage2b_b1/` 与 `docs/EXPERIMENT_LOG.md` §6，锁定 `precision: fp32, compile: false`） |
| B2 | `--init-from` + LR warmup、masked-245 forward KL Anchor、PFSP 对手池 `opponent_pool.py` 与 `2/4/2/0` 席位混合器 | **已完成**（PR #21 已合；node01 4 卡 `stage2b_b2_smoke` 20 轮热启 + 21～22 轮 `--resume` 全部过线：`kl_anchor_first_mb=5.04e-09`、全 22 轮 `max ratio_err=6.20e-06`、0 NaN、稳态 `20.6s/iter`） |
| **B3** | 4 卡 `fp32_eager` Run 1（800 轮 + 32/32 三把尺子复评）、`r1v0_audit.json`、6 组 small 消融、波次封顶 PFSP + bf16 冻结快照提速（PR #26）、Side-Worker 队列实时看板（PR #27） | **主线与 6 组 small 消融已完成归档**（`results/stage2b_run1/`、`results/stage2b_audit/`、`results/stage2b_ablations/`）；Run 1 `step 800` T3 `2.79/2.62`、R2 Policy-Map `32/80 (40.0%)`、R3 `+11.72`（`step 650` 峰值 `+16.99`，`step 725` sample T3 `2.70`，`step 550` greedy T3/T4 `2.57/5.43`）；small 消融明确否决 `gae_lambda=1.0` 并保留 `entropy_mode=joint` |
| **Stage 2C 代码** | `2/2/1/3` 自适应标定库控制器、`stats` 隐藏计数往返、`LibraryTurnIndex` 共享索引、`scripts/build_stage2c_library.py`、`grad_norm_clip=0.5` + 后期余弦 LR 衰减、`configs/ppo_stage2c_run1_paper18m.yaml`、`docs/runbooks/stage2c-node01.md` | **已合入 `main`（PR #28 `e376717`）**，354 单测全绿 + Codex 2 轮红队审阅归档于 `docs/audits/2026-12-06_codex_stage2c_adaptive_library.md` |

---

## 2. 文档地图

| 文件 | 内容 |
|---|---|
| `AGENTS.md` | 项目约定、不变量（§3）、审阅规则（§4，含轮数上限）、合规边界（§5） |
| `docs/superpowers/specs/2026-12-05-stage2-foundation-design.md` | Stage 2 设计（三把尺子、监控、回传、调度、训练机制框架、版本策略）。**改设计只做局部替换，并在 §8 记录** |
| `docs/superpowers/plans/2026-12-05-stage2a-foundation-plan.md` | 2A 的 15 个任务（已完成） |
| `docs/superpowers/plans/2026-12-05-stage2b-training-plan.md` | **2B 的 8 个任务（B1/B2/B3 里程碑、接口、测试、审阅重点）** |
| `docs/runbooks/stage2b-node01.md` | Stage 2B node01 操作手册（2C 建库核查、4 卡 Run 1、副卡评估与消融） |
| `docs/runbooks/stage2c-node01.md` | **Stage 2C node01 操作手册（构建 `R2C` 混合库、前置审计、4 卡 `2/2/1/3` 启动与冻结尺评估）** |
| `docs/audits/` | 每个里程碑的 Codex 审阅原文；Stage 1 的独立诊断 |
| `docs/research/` | Gemini 调研报告（数据源、方法、评估、提速） |
| `docs/backlog.md` | 审阅里的 P2 与非阻塞项 |
| `docs/EXPERIMENT_LOG.md` | 已核实的训练与评估结果 |
| `results/<run>/` | 进 Git 的小汇总（metrics、eval 汇总） |

---

## 3. 分工与流程（Koro 2026-12-05 更新）

- **主力开发、数据分析与计划**：由 **Antigravity** 承担（Claude Code 当前额度用尽，有额度时可继续参与架构把关）。
- **审阅者必须和作者来自不同模型家族**（`AGENTS.md` §4）：改训练核心、评估口径或阶段配置的代码由 **Codex（GPT）** 独立只读审阅；科研设计轮由 **Codex（`xhigh`）** 独立给出诊断与参数建议，Antigravity 整理共识与分歧交 Koro 拍板。看板展示、文案与低风险小修免审，不落盘 `docs/audits/`。
- **审阅轮数上限**：最多 2 轮。第 1 轮没有 P0/P1 就结束；有的话修完开第 2 轮，第 2 轮只核对这些修复。只有 P0/P1 阻塞合并，P2 记 `docs/backlog.md`；第 2 轮后仍有争议的 P1 交 Koro 决定，不开第 3 轮。优先做结构性修复（例如白名单），不要逐条打补丁。
- **作者也别过度防御**：只做计划写明的内容；想加计划外的防御代码，先列出来问。
- **每个里程碑一个 PR 到 `main`，由 Koro 合并**。
- **给 Koro 的命令一律直接写在对话里**（他不看 PR 正文）：要他在 node01 上执行的，就给一整段可直接粘贴的 bash，并说明成功时应看到什么。
- 每个任务至少一次提交，提交信息写清楚做了什么；不要合并 PR，不要 force push。

---

## 4. 环境与操作模板

### 本机（Windows）
- conda 环境 `autoHeartStoneTavern`。
- 测试：`PYTHONPATH=<repo>/src`，`AUTOTAVERN_BENCH_ROOT=<AutoTavern 仓库>/tavernbench`，`pytest -v` 全绿（当前 354 项），不跳过 DDP 与数值一致性测试。
- 本机数据根目录用环境变量 `AUTOTAVERN_LOCAL_DATA_ROOT` 指定，**不要写进仓库**。

### node01（8 × RTX 4090 48GB，Koro 手动执行命令）
每段命令都以这几行开头（新登录的 shell 不会自动设 `AUTOTAVERN_ROOT`；直连 GitHub 会超时，要走代理）：

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern"
git pull https://ghfast.top/https://github.com/KoroLiu/autoHeartStoneTavern main && git log --oneline -1
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"; export PYTHONPATH="$PWD/src"
```

- checkpoint 位于 `$AUTOTAVERN_ROOT/runs/<run>/checkpoints/ckpt_step_XXXXXXXX.pt`（完整版）和 `slim_step_XXXXXXXX.pt`（精简版）。
- 训练用 `bash scripts/run_stage_tmux.sh <会话名> <卡数> <model_cfg> <train_cfg> <run名> [--init-from <ckpt>] --wait-idle`；评估等副任务用 `bash scripts/run_side_worker.sh <会话名> <卡数> "<命令>"`（被别人占卡时会让出，之后自动续跑；`"<命令>"` 写法禁区见 §5 第 11 条）。
- 用卡规矩：最多同时占 4 张；连续两次、间隔 30 秒都没有外来进程才算空闲；一次运行中途不改卡数。
- 磁盘：`/home` 剩余空间有限，`runs/` 上限 15 GB；精简 checkpoint 上传 VPS 成功后才会在本地删除。
- 复用现有 conda 环境，不要新建（实验室下载很慢）。
- 评估命令带 `--push-run <run名>`，结果自动传到 VPS。

### VPS（私人服务器：训练面板 + 数据接收）
- 接收服务：`scripts/dashboard_receiver.py`，以后台常驻进程运行，环境变量来自 VPS 上的 `~/.autotavern_vps.env`。部署方法：先备份，再替换文件、重启，最后验证健康检查。
- 训练过程中 node01 会自动推送 `metrics.jsonl`、面板与微信通知（WxPusher）；M3 之后，精简 checkpoint、资源、诊断、评估明细也会自动上传。
- 本机拉取：`python scripts/pull_vps_data.py --list`、`--run <run> --what metrics,evals,diagnose,resources,ckpt`（按 sha256 增量拉取并校验）。配置从仓库根目录、已被 gitignore 的 `.env.vps.local` 读取。
- SSH 登录 VPS 走 2222 端口（22 端口经本机代理会在握手阶段超时）。

---

## 5. 已知事实与坑（别再踩）

1. **模拟器版本固定 37.0.2**，训练、评估全部在这个版本上做。线上已经是 37.2。Stage 3 之前必须先让模拟器跟上线上版本，再在新版本上接着训一段。
2. **R1 难度档用的是"相对 bots 的阶梯"**（基准 × 1 / 1.5 / 2.25 / 3.375），不和 MMR 挂钩。Firestone 37.2 的分档曲线不分强弱（赛季重置加幸存者偏差），只作参考；37.0.x 的分档曲线已经拿不到。和 MMR 对齐放到 R1-v1（2B，用旧回放）和 Stage 3。
3. **Firestone 归档**（统计快照 + 1,000 局回放）在仓库外：本机和 VPS 私人目录各一份。798 局 build 255790 的规则是 **37.0.3**（和 37.0.2 有少量差异），202 局是 37.2。原始数据和由它推出的曲线都不进 Git，只限个人非商业研究。
4. **Stage 1 的文本 embedding 全是 0**（训练机缺 `sentence_transformers`）。checkpoint 里存的是零表，加载后会覆盖代码生成的表；用 `provenance.text_emb_report` 查实际生效的表。
5. **4v4 mixed 的名次上限是 2.5**（learner 占 4 席），所以 Stage 1 的"300 轮后不涨"主要是对手太弱。
6. **评估要看置信区间**：L-575 和 L-600 只差 25 轮，TavernBench 决策题准确率就差了 4 个百分点。不要拿单个 checkpoint、单次小样本下结论。
7. **审阅会越滚越多**：M1 曾经审了 6 轮，原因是计划写"修到 GO 为止"，没有上限。现在按第 3 节的上限执行。
8. **子会话或后台任务可能停在"等结果"不动**：看到停住就提醒它继续。
9. **R1-v0 阶梯倍率经 512 局复评核实可用**（2026-12-05 M5 正式复评，每档 512 局、`SEEDSET_ACCEPT`）：此前 16 局 smoke 下 T4 看似 7.00，但 512 局正式样本下 L-600 在 T0～T4 分别为 `1.588 / 1.318 / 1.920 / 3.682 / 6.395`（T4 吃鸡率 10.0%、前四率 20.7%，显著优于 S-200 的 `7.553`），且全部四档缩放系数落在 `[0.5, 2]` 的比例均大于 93%。是否在 2B 调整倍率交由 Codex 科研设计轮评估；改倍率等于换尺子，新旧结果不能混比。
10. **18M 训练瓶颈已由剖析实测定位，精度已按 B1 实测锁定 `fp32_eager`**：2 卡 RTX 4090 DDP 下，`small`（3M）以 rollout 为主（70.5%），但 `paper18m`（18M）**73.0% 耗时在模型推理与 PPO 更新**（update 占 57.1%，CUDA 热点为 FP32 GEMM `addmm`/`sgemm`），`env_step` 仅占 14.7%，`ddp_sync` 仅 1.6%。B1 四格实测（见 `docs/EXPERIMENT_LOG.md` §6.2）确认 `torch.compile` 负收益/冷启动开销大，`bf16` 首 minibatch `max|ratio−1| = 3.02e-3 > 1e-4` 未过数值门，因此 Stage 2B 统一锁定 `precision: fp32, compile: false`。
11. **`run_side_worker.sh` 的 `"<命令>"` 禁止直接写 shell 操作符**（见 2026-12-05 B2 冒烟踩坑）：`lab_guard.py --side-worker` 用 `shlex.split` + `Popen(shell=False)` 执行 `--cmd`，不经 bash 解释，直接写 `&&`、`||`、`;`、`|`、`>` 等会把符号当成普通参数传给前一条命令（现已由 `lab_guard.parse_side_worker_cmd` 拦截并报错退出）。多步或含重定向的副任务须先写成独立脚本（如 `/tmp/xxx.sh`），再传 `"bash /tmp/xxx.sh"`。

---

## 6. 下一步

### Stage 2D（限额验证）与 Stage 3（37.2+ 离线迁移）并行推进（基于 `docs/audits/2026-12-07_codex_stage2c_rl_dynamics.md`）
1. **0 训练成本判别（优先）**：
   - 给已完成训练的两组 18M 对照（`stage2b_ctrl_4v4_paper18m`、`stage2b_ctrl_no_anchor_paper18m`）的 `slim_step_00000100.pt` 补跑冻结三把尺子外考，闭合 Stage 2B 因果归因；
   - 对 `2C-800` 做 128 对配对 T4 seed 的「原 `ActionFilter` vs 仅屏蔽立即恢复原阵型的逆换 `Move`」诊断，确认零战术误伤并量化撤销与决策节省量。
2. **Stage 2D 短实验（按门禁推进，不盲跑 800 轮）**：
   - **机制 A（效率与动作卫生）**：保留 `move_cap=6`，新增「紧接上一次成功 `Move` 后屏蔽立即恢复原阵型的逆换」+ 分族 `filter_cap_hits` 计数，以 `2C-800` 同起点跑双臂 100 iter（约 7.2 GPU·h）；过线门槛为 T4 greedy Turn 10/12 `move_undo` 降 ≥50%、每局决策降 ≥5%、配对 T3/T4 名次上界不劣于 +0.15 名；
   - **机制 B（T4 8～10 回合存活与抗压）**：仅在机制 A 分清后，跑 `75% T3.25 + 25% T3.75` 混合难度桌 vs `100% T3.25` 对照（100 iter），过线门槛为独立 seed T4 greedy 改善 ≥0.20 名且 T3 退化上界 ≤0.15 名。
3. **Stage 3 离线迁移（可立即并行启动）**：
   - 保留 `stage2c_run1_paper18m slim_step_00000800.pt` 作为 37.0.2 综合基线权重；同步开始把模拟器 `TavernGym` 从 37.0.2 升级/对齐到线上 37.2+（卡池、观测、动作、终局语义），在 37.2+ 单独建考场验收后再接入只读实战建议。
