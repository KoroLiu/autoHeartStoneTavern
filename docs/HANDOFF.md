# 交接文档（任何 Agent 接手开发前先读）

> 每完成一个里程碑更新本文件。最后更新：2026-12-05（Stage 2A M4 合并、node01 smoke 通过）。
> 读完本文件后，再读 `AGENTS.md`、当前阶段的设计文档和计划（见第 2 节）。

---

## 1. 现在做到哪了

**总目标**：开源一个酒馆战棋 AI，强度最终达到真人天梯 13,000～15,000 MMR。

| 阶段 | 内容 | 状态 |
|---|---|---|
| Stage 1 | 18M 模型在 4v4 mixed bots 里热身（`paper18m_stage1`） | 完成。结论见 `docs/EXPERIMENT_LOG.md` 与 `docs/audits/2026-12-04_codex_stage1_rl_dynamics.md` |
| **Stage 2A** | 地基：三把尺子、全量监控、数据回传、4 卡调度、基线复评 | **进行中**，见下表 |
| Stage 2 设计轮 | Codex（xhigh）根据 2A 基线设计 2B/2C 训练机制，Koro 拍板 | 未开始，2A 完成后做 |
| Stage 2B/2C | 历史快照对手池 + KL Anchor 接着训 → 切入校准对手库 | 未开始 |
| Stage 3 | 模拟器跟上线上版本 → 真人对局（模型给建议，Koro 操作） | 未开始 |

**Stage 2A 里程碑**（计划：`docs/superpowers/plans/2026-12-05-stage2a-foundation-plan.md`）

| 里程碑 | 任务 | 状态 |
|---|---|---|
| M1 | 溯源清单、统计工具、R2 拆分 TavernBench、逐回合诊断 | 已合并（PR #10） |
| M2 | 训练核心修正、监控字段、资源采样、精简 checkpoint | 已合并（PR #12），node01 20 轮试跑通过 |
| M3 | VPS 分块上传与增量拉取、4 卡调度与副任务 | 已合并（PR #13），VPS 接收端已部署，旧 checkpoint 已全部上传并核对 sha256 |
| M4 | 对手库（R1-v0 相对阶梯）、R1 评估、R3 版本互打、评估套件 | 已合并（PR #14）；node01 已生成 R1-v0 库（`$AUTOTAVERN_ROOT/data/r1v0/`）与 R3 留出参照池（`$AUTOTAVERN_ROOT/data/r3_pool/`）；L-600 三把尺子 smoke 全通 |
| **M5** | 耗时剖析、node01 手册、4 个基线 checkpoint 的正式复评 | **下一个**（计划 Task 15） |

---

## 2. 文档地图

| 文件 | 内容 |
|---|---|
| `AGENTS.md` | 项目约定、不变量（§3）、审阅规则（§4，含轮数上限）、合规边界（§5） |
| `docs/superpowers/specs/2026-12-05-stage2-foundation-design.md` | Stage 2 设计（三把尺子、监控、回传、调度、训练机制框架、版本策略）。**改设计只做局部替换，并在 §8 记录** |
| `docs/superpowers/plans/2026-12-05-stage2a-foundation-plan.md` | 2A 的 15 个任务（接口、测试、命令模板） |
| `docs/audits/` | 每个里程碑的 Codex 审阅原文；Stage 1 的独立诊断 |
| `docs/research/` | Gemini 调研报告（数据源、方法、评估、提速） |
| `docs/backlog.md` | 审阅里的 P2 与非阻塞项 |
| `docs/EXPERIMENT_LOG.md` | 已核实的训练与评估结果 |
| `results/<run>/` | 进 Git 的小汇总（metrics、eval 汇总） |

---

## 3. 分工与流程（Koro 2026-12-05 定）

- **写代码**：接下来由 **Antigravity** 写；额度不够时由 Claude Code 子会话或 Codex 接手。
- **审阅者必须和作者来自不同模型家族**（`AGENTS.md` §4）：Antigravity 或 Claude 写的代码由 **Codex** 审；Codex 写的代码由 Claude 或 Antigravity 审。
- **Claude Code** 负责：方案、计划、架构；审"架构关键"的里程碑（改训练核心、对手池、评估设计）；读回传数据、写实验结论。
- **审阅轮数上限**：最多 2 轮。第 1 轮没有 P0/P1 就结束；有的话修完开第 2 轮，第 2 轮只核对这些修复。只有 P0/P1 阻塞合并，P2 记 `docs/backlog.md`；第 2 轮后仍有争议的 P1 交 Koro 决定，不开第 3 轮。优先做结构性修复（例如白名单），不要逐条打补丁。
- **作者也别过度防御**：只做计划写明的内容；想加计划外的防御代码，先列出来问。
- **每个里程碑一个 PR 到 `main`，由 Koro 合并**。
- **给 Koro 的命令一律直接写在对话里**（他不看 PR 正文）：要他在 node01 上执行的，就给一整段可直接粘贴的 bash，并说明成功时应看到什么。
- 每个任务至少一次提交，提交信息写清楚做了什么；不要合并 PR，不要 force push。

---

## 4. 环境与操作模板

### 本机（Windows）
- conda 环境 `autoHeartStoneTavern`。
- 测试：`PYTHONPATH=<repo>/src`，`AUTOTAVERN_BENCH_ROOT=<AutoTavern 仓库>/tavernbench`，`pytest -v` 全绿（当前约 240 项），不跳过 DDP 与数值一致性测试。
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
- 训练用 `bash scripts/run_stage_tmux.sh <会话名> <卡数> <model_cfg> <train_cfg> <run名> --wait-idle`；评估等副任务用 `bash scripts/run_side_worker.sh <会话名> <卡数> "<命令>"`（被别人占卡时会让出，之后自动续跑）。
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
9. **R1-v0 阶梯倍率可能太陡**（2026-12-05 L-600 smoke，每档仅 16 局、随机采样）：T0 2.00、T1 1.25、T2 1.94、T3 3.31、T4 7.00（95% 区间 5.9～7.8）。T4 对 L-600 几乎全输。好的顶档应是"现在打不过、训练后有望追上"。等 M5 正式复评（每档 512 局）后再决定是否改倍率（候选 1 / 1.4 / 1.9 / 2.6）；改倍率等于换尺子，新旧结果不能混比。

---

## 6. 下一步

### M5（计划 Task 15）——下一个由 Antigravity 做
- 前置已就绪：R1-v0 库、相对阶梯曲线、R3 留出参照池都已在 node01 生成（路径见第 1 节 M4 行），正式复评直接复用，不要重新生成库（否则种子和条目会变）。
- 写 `scripts/profile_iter.py`（耗时剖析）、`docs/runbooks/stage2a-node01.md`（node01 操作手册），以及 `results/stage2a_baselines/README.md`。
- 在 node01 上（Koro 执行）：
  1. 正式规模复评 S-200、L-575、L-600、rung1_v2-875：`eval_suite --seedset accept --r1-games 512 --r3-tables 256 --r2 network,lookahead`，用 `run_side_worker.sh` 启动；
  2. small 与 18M 各跑一次耗时剖析。
- 结果回传 VPS 后，由 Claude 拉取，把基线表（含样本量和置信区间）写进 `docs/EXPERIMENT_LOG.md`。
- 审阅：Codex 审代码；Claude 读结果。

### 之后
1. **Codex 科研设计轮（xhigh）**：输入 2A 基线、剖析和资源数据，以及两份审计/调研；产出 2B/2C 的对手配比、KL Anchor 参数、消融优先级，以及尺子本身是否合理。Claude 列出共识与分歧，交 Koro 拍板，再更新设计文档 §5.5。
2. **Stage 2B 计划 → 实现**：`--init-from`、KL Anchor、`opponent_pool.py`（PFSP 快照池，留出参照 `HELD_OUT` 永远不进训练池）、small 消融实验（type_only 熵、λ=1.0、特权 critic、真实文本 embedding、bf16）。
