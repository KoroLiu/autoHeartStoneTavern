# 交接文档（任何 Agent 接手开发前先读）

> 每完成一个里程碑更新本文件。最后更新：2026-12-08（**Stage 3 / S3-M0 + S3-M1a + S3-M1b 全部双端验收收官**：37.2 引擎、真实卡牌规则文本向量与 4 × RTX 4090 固定步长高并发底座均已在本机与 `node01` 验绿；4 卡 4090 实测完成并锁定正式训练默认档位 **`TF32 · 256 局/卡 × 256 步 · 微批 2048`**（`11,156.1 决策/秒` / `3.00×` / `4,016 万决策每小时` / 首小批最大比率误差 `1.43e-6 < 1e-4` / `23.64 GiB/卡`），`BF16 · 256 局 · 微批 2048` 留作已验可选高速档（`3.85×` / `5,154 万决策每小时`）。新对话直接从 **S3-M2** 起步）。
> **新对话冷启动必读顺序**：① 本文件 `docs/HANDOFF.md` → ② `AGENTS.md` → ③ `docs/PROJECT_GUIDE_ZH.md`（全白话全景与反思） → ④ `docs/STAGE3_BLUEPRINT_37_2.md`（37.2 五大底座蓝图）。

---

## 1. 现在做到哪了

**总目标**：开源一个酒馆战棋 AI，在当前线上版本（37.2+）上靠扎实底座与足够训练规模，最终达到真人高分段（13,000～15,000 MMR）水平，并提供合规只读实战建议。

| 阶段 | 内容 | 状态 |
|---|---|---|
| Stage 1 | 18M 模型在 4v4 mixed bots 里热身（`paper18m_stage1` / `L-600`，8,040 万决策） | 已完成（`docs/EXPERIMENT_LOG.md` §1～§2） |
| Stage 2A | 地基：三把尺子（R1/R2/R3）、全量监控、VPS 回传、4 卡调度、基线复评、耗时剖析 | 已完成（PR #10～#17，`docs/EXPERIMENT_LOG.md` §5） |
| Stage 2B | `fp32_eager` 锁定 + PFSP `2/4/2/0` + KL Anchor 主线 800 轮（5,240 万决策）+ 6 组 small 消融 + 2 组 18M 因果对照 | 已完成并双盲复盘（`docs/EXPERIMENT_LOG.md` §6～§7、§8.3，`docs/audits/2026-12-07_cross_model_stage2b_controls.md`） |
| **Stage 2C** | 校准训练库（`R2C`：`stats` 往返 + 策略轨迹补强）+ `2/2/1/3` 自适应难度控制器 + 800 轮（5,240 万决策） | **已完成并冻结为 37.0.2 官方基线**（`stage2c_run1_paper18m slim_step_00000800.pt`：R1 T3 `2.35/2.23`、T4 `5.25/5.09`、R2 Decision `37.46%`、R3 `+16.01`） |
| Stage 2D | 机制 A（禁立即撤销 Move，128 对离线诊断证伪跳过）；机制 B（`75% T3.25 + 25% T3.75` vs `100% T3.25` 双臂 100 轮，三方同种子外考 + 双盲复盘确认无显著增益，仅轻度压低酒馆等级） | **已完成并正式收官 37.0.2**（`results/stage2d_mB/stage2d_mB_summary.json`、`docs/audits/2026-12-07_cross_model_stage2d_mB.md`、`docs/EXPERIMENT_LOG.md` §8.4～§8.5） |
| **Stage 3（当前焦点）** | **全面转向 Patch 37.2（Season 15）与五块底层底座重建**：① 接入社区 MIT 开源 `PrentendYan/taverngym-37.2`（含 Rust 原生对手库 `LibrarySpec`）；② 打开真实卡牌规则文本向量 `card_text_emb.npy`（彻底告别全 0 文盲）；③ 论文级固定步长大并发（`256 局/卡 × 256 步`）+ 大 `micro_batch=2048` + `TF32/BF16` 压测，把 4 × 48GB 4090 吞吐放大 3～3.85 倍；④ 引入原论文 `TA-3` 思路的 `first-place goal` 冲冠奖励动力学；⑤ 构建合规高质量 37.2 对手库 | **S3-M0 / S3-M1a / S3-M1b 全部双端完成**（PR #41～#44，`node01` 4 × 4090 实测已锁定默认档 `TF32 · 256 局 · 微批 2048`）；**下一里程碑：S3-M2**（高质量 37.2 对手库 + 冻结 37.2 考场 + 冲冠残局奖励） |

---

## 2. 文档地图

| 文件 | 内容 |
|---|---|
| **`docs/PROJECT_GUIDE_ZH.md`** | **全白话项目全景总览、术语词典、与原论文/社区对比及 37.0.2 四条深刻复盘（Koro 随时查阅）** |
| **`docs/STAGE3_BLUEPRINT_37_2.md`** | **Stage 3（37.2）五大底座升级调研蓝图与 S3-M0～M3 路线图（新对话行动纲领）** |
| `AGENTS.md` | 项目约定、不变量（§3）、跨模型审阅规则（§4，核心大改默认单轮、小改免审）、合规边界（§5） |
| `docs/EXPERIMENT_LOG.md` | 37.0.2 全流程已核实的训练与评估账本（§1～§8.5） |
| `docs/RESEARCH_AND_ROADMAP.md` | 原论文与社区早期调研笔记 |
| `docs/audits/` | 历次 Codex 红队代码审阅与双盲 `cross-model-review` 综合报告 |
| `docs/backlog.md` | 审阅里的 P2 与非阻塞项 |
| `results/<run>/` | 进 Git 的脱敏小汇总（metrics、eval 汇总） |

---

## 3. 分工与协作方式（2026-12-07 Koro 最新定调）

- **沟通风格**：对 Koro **默认全用大白话中文汇报**，尽量不堆砌未解释的英文缩写和统计黑话；如必须提代号或专业指标，随手在括号里用一句人话说明含义。
- **主力开发、数据分析与设计**：由 **Antigravity** 在本地独立工作树（`<worktree-root>/<repo>-<feature>`，分支 `agy/<feature>`）完成；全仓测试 + 隐私扫描通过后推分支开 PR，**等 Koro 说「合」再用 `gh pr merge` 合并并清理工作树**。
- **`node01` 显卡执行与运维**：**炉石项目已彻底与视频项目拆开，不再使用 `lab_queue` / 方案 A**。涉及 `node01` 跑卡的任务，我们给出清晰、完整、带明确验收口径的 bash 命令，由 Koro 交给实验室侧的 **Codex 运维搭档**去执行、盯卡、排错并回传结果到 VPS（提醒 Koro 下达指令时顺带写明「已授权使用 `env_node01.sh` 里的 VPS 看板端，保留 `--push-run` 与状态上报」即可实时在 VPS 看板看到进度）。
- **跨模型审阅纪律**（`AGENTS.md` §4 & `cross-model-review` skill）：
  - 代码红队审阅边界与单轮默认规则见 `AGENTS.md` §4（仅训练核心大改默认跑 1 轮，小改/工具/测试/看板/文档免审）。
  - 重大科研诊断、实验归因与下一阶段方案设计：严格执行 `cross-model-review` 四步法（先盲审落盘 → 去引导外审 → 源码/数据核验 → 三栏综合汇报）。

---

## 4. 环境与关键路径

### 本机（Windows）
- 独立双 conda 环境：`autoHeartStoneTavern`（冻结的 37.0.2 环境）与 **`autoHeartStoneTavern372`**（Stage 3 新 37.2 引擎环境，`N_CARDS=4288`、`source_hash=2151d60ffc08a9a6`）。
- 全仓测试：`PYTHONPATH=<repo>/src`，`AUTOTAVERN_BENCH_ROOT=<AutoTavern 仓库>/tavernbench`，`pytest -v`（当前 37.2 环境 **416 passed, 0 failed**，37.0.2 环境向后兼容全绿）。
- 37.2 一键体检：`python scripts/verify_engine_37_2.py`（核验 `preset="37.2"`、时空扭曲、`Resilient`/`Mission`、`observe_into` 逐位一致、Rust 原生 `LibrarySpec` 零报错且多线程一致）。
- 37.2 卡牌规则文本向量构建：`python scripts/build_card_text_emb.py --out <data-root>/stage3/card_text_emb_37_2.npy`（默认 `BAAI/bge-small-en-v1.5`，实测 `4288 × 384`，`4287/4287` 100% 覆盖，`sha256=74890263e820c79a0f59b8ce1c77fc34fdc30670c4df1ca6466b4de97156646d`，`sim_catalog_sha256=310a877b292a8442a21404c004e9eda2431e61274b99a732934caf34e71eb183`；下载遇 `hf-xet` 代理报错时加 `HF_HUB_DISABLE_XET=1`）。
- 本机大数据归档根目录（不进 Git）：由环境变量 `AUTOTAVERN_LOCAL_DATA_ROOT` 指定。

### node01（8 × RTX 4090 48 GB）
- 仓库与数据在 `$HOME/autoHeartStoneTavern/`（通过 `$AUTOTAVERN_ROOT/env_node01.sh` 加载）；直连 GitHub 易超时，拉代码走 `https://ghfast.top/https://github.com/KoroLiu/autoHeartStoneTavern`。
- 独立 37.2 环境：`$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern372`（已独立装好 `taverngym-37.2`、`torch 2.9.1+cu128`、`sentence-transformers 6.3.0`、`openskill 6.2.0`，`pip check` 全绿；旧 37.0.2 环境保留冻结）。
- 37.2 真实卡牌规则文本向量：`$AUTOTAVERN_ROOT/data/card_text_emb_37_2.npy`（含同名 `.manifest.json`，`4288 × 384`，`4,287/4,287` 100% 覆盖，已与引擎目录哈希和 SHA-256 严格验过）。
- 用卡纪律与空间：单用户最多同时占 4 张；严格遵守 `--wait-idle` 等空闲卡与副任务自动礼让；`/data` 为他人分区无写权限，`/home` 清理缓存后可用约 `28 GiB`（高于 `20 GiB` 训练启动门槛），`runs/` 上限 15 GB，大权重靠 VPS 与 GitHub Releases 留存。
- 37.0.2 冻结基线权重：`runs/stage2c_run1_paper18m/checkpoints/slim_step_00000800.pt`（VPS 已备份）。

### VPS（只读监控与数据中转）
- 通过 `ssh autotavern-vps`（2222 端口）或 `python scripts/pull_vps_data.py`（读取 gitignored `.env.vps.local`）增量拉取遥测与评测明细。

---

## 5. 关键历史事实与防踩坑清单

1. **37.0.2 冻结基线是 `2C-800`**：不要在已过时的 37.0.2 上继续做小步数局部微调。
2. **绝不再出现 `text_emb = 0`**：Stage 3 启用真实卡牌规则文本向量 `card_text_emb.npy`，并在训练启动时硬校验非零覆盖率 `>= 90%`，缺失直接报错退出。
3. **Stage 3 吞吐与精度已实机锁档（`docs/EXPERIMENT_LOG.md` §9）**：4 × RTX 4090 实测确认 **`256 局/卡 × 256 步 + 微批 2048`** 是吞吐甜点（512 局反而略慢且显存翻倍，直接淘汰）。按 Koro 拍板，Stage 3 正式训练**默认锁定 `TF32 · 256 局 / 微批 2048`**（`11,156.1 决策/秒`，`3.00×`，每小时 `4,016 万决策`，7.7 小时训完 3.1 亿决策，单卡峰值显存 `23.64 GiB`，首小批最大比率误差 `1.43e-6 < 1e-4` 零训歪风险）；`BF16 · 256 局 / 微批 2048`（`14,317.9 决策/秒`，`3.85×`，每小时 `5,154 万决策`，`13.95 GiB/卡`，比率误差 `1.89e-3`，KL 低精度门禁已过）保留作可选高速档。
4. **合规数据源边界（`AGENTS.md` §5）**：本机与 VPS 私有目录已有 Firestone 统计快照与 1,000 局回放（其中 **202 局已是 37.2**），仅限个人非商业研究、**严禁进 Git**；严禁抓取 `ai-train=no` 站点（如 `nomi.gg`）；严禁任何客户端自动化或内存读写。
5. **Side-Worker 命令禁区**：`run_side_worker.sh` 经 `shlex.split` + `Popen(shell=False)` 执行，严禁在 `"<命令>"` 里直接写 `&&`、`||`、`;`、`|`、`>`，多步命令必须先写成独立脚本。
6. **37.2 引擎两大防踩坑细节**：① `RulesConfig::default()` 仍为旧规则，跑 37.2 必须显式传 `config={"preset": "37.2", ...}`（可用 `build_env_config(preset="37.2")`）；② `taverngym.game_version()` 仍返回 `"36.6.3.253932"`，识别 37.2 引擎统一用 `env_runner.taverngym_capabilities()`（探针 + `source_hash`）。

---

## 6. 新对话第一步（直接进入 S3-M2）

- **已完成（无需返工）**：
  - ✅ **S3-M0（37.2 引擎接入与双端核验）**：固定 `PrentendYan/taverngym-37.2 @ 90ee2b55bb6c8ac8a2890316378116adac5b221d`，`preset="37.2"`、时空扭曲、`Resilient`/`Mission`、`observe_into` 与 Rust 原生 `LibrarySpec` 均已双端验绿（PR #41）。
  - ✅ **S3-M1a（真实卡牌识字与防退化硬门禁）**：`card_text_emb_37_2.npy`（`4288 × 384`，100% 覆盖）已在双端生成并配齐启动强校验 + DDP 协调报错（PR #42）。
  - ✅ **S3-M1b（固定步长高并发底座与 4×4090 锁档）**：`FixedStepRolloutCollector` + `env_preset="37.2"` + 压测脚本落地（PR #43），`node01` 4 × 4090 实测完成并锁定默认档 **`TF32 · 256 局/卡 × 256 步 · 微批 2048`**（`3.00×`、`4,016 万决策每小时`）。
- **新对话立刻推进**：
  1. **S3-M2（高质量 37.2 对手库 + 冻结 37.2 考场 + 争第一残局奖励）**：
     - 结合现有合规 37.2 数据源（本机/VPS 私有目录里 202 局 37.2 回放 + 引擎自采高强度 37.2 策略轨迹）构建面向 **Rust 原生 `LibrarySpec`** 的 37.2 分层训练库与严格零泄漏的独立冻结 37.2 考场（`R1-37.2` + `R3-37.2`；评估 `TavernBench` 在 37.2 下的兼容范围）。
     - 接入原论文 `TA-3` 思路的 **`first-place goal` 冲冠残局奖励**（把「苟前四」的保守策略拉向「升五六本做核心大阵容冲第一」），先做严谨离线/小规模验证。
  2. **S3-M3（37.2 大规模正式开训）**：基于锁定的 `TF32 · 256 局 / 微批 2048` 底座（4,016 万决策/小时）开跑 37.2 主线长训（单阶段 1.5 亿到 3.1 亿+ 决策），验证高本流派与后期成长涌现。
