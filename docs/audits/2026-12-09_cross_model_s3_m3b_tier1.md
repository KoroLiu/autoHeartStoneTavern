# 跨模型双盲复盘：S3-M3b「一本战神」根因诊断与 Stage 3 Phase 2 方案设计

- **日期**：2026-12-09
- **评审对象**：`s3_m3b_main_paper18m`（Patch 37.2，1,300 轮 / 3.41 亿决策 / 9.31 小时，`main@213b483`）
- **评审模型**：Antigravity（主研盲审落盘） vs 本地 OpenAI `codex` CLI（`gpt-6.2-astra`，纯脱敏事实包、零引导假设独立诊断）
- **实证来源**：`results/s3_m3b/s3_m3b_summary.json`、本地 16 局 37.2 实机复盘、`T3/T4 greedy` 256 局存活与战力曲线、32 局配对反事实升本探针、空商店 `Freeze` 实机核验

---

## 一、实证前提（已排除模拟器 Bug）

1. **零模拟器漏洞**：在 37.2 实机 16 局逐回合复盘中，第 6 回合小饰品/小时间扭曲（Minor Timewarp）与第 9 回合大时间扭曲（Major Timewarp）按官方 37.2 规则提供与酒馆等级解耦的高本成长引擎（如 `Timewarped Reverber Drake`、`Timewarped Whelp Smuggler`、`Timewarped Morchie`、`Timewarped Prismscale` 等）。第 4 局逐回合数值核验显示，1 本状态即可靠每回合全队 `+12/+48` 与回响咆哮 `+27/+93` 在第 14 回合叠到 `2,682` 身材。
2. **「一本战神」的真实经济诱因**：S3-M3b 训练对手库上限仅到 `T3.25`（第 15 回合中位身材约 `1,315`）。靠 1 本高节奏锁血 + 第 6/9 回合时空扭曲核爆，模型在训练中达到 **`72.3%` 吃鸡率**（冻结 `T3 greedy` `2.91`、吃鸡 `57.8%`），导致 `Upgrade` 动作被自然压死到中位概率 `0.02%`（3,507 次合法机会仅选 23 次 = `0.66%`）。
3. **两个此前未发现的硬事实**：
   - **`T4_greedy` 82.5% 的第八名死在第 9 回合之前**：256 局 `T4 greedy` 中 177 局拿第 8 名，存活曲线在第 8→9 回合从 `224 → 110` 断崖腰斩（146/177 没活到第 9 回合大时间扭曲）。
   - **空商店 `Freeze` 漏洞**：`ActionFilter.no_refreeze` 此前只检查 `F_FROZEN > 0.5`，但当商店被买空时，Rust 引擎里 `Freeze` 依然合法且不置 `F_FROZEN = 1`，导致同一回合可连点 9 次纯空转 `Freeze`（实机验证下一回合商店完全相同）。
   - **32 局配对反事实升本探针（`T0`）**：在 `Turn >= 6` 且 1 本可买升本状态强迫升 1 本，原策略 `1.094`（吃鸡 `90.6%`，最高本 `2.31`） vs 强迫升本 `1.125`（吃鸡 `90.6%`，最高本 `3.16`），配对差 `+0.031`（3 赢 3 输 26 平），证明强行升本不会让 `step 1300` 崩盘，策略具备平滑泛化到高本的基础。
   - **单卡拖尾 100% 归因**：PR #49 遥测证实，全盘 115 次超过 45 秒的慢轮里，**`115/115`（100.0%）都由单卡 `t_batch_pack > 15s` 引起**（Rank 1 占 115 次、Rank 2 占 1 次，累计浪费约 55 分钟）。

---

## 二、三栏双盲共识与分歧对照表

| 议题 | Antigravity 盲审方案 | Codex (`gpt-6.2-astra`) 独立方案 | 核验后最终拍板 |
|---|---|---|---|
| **是否给升本加人工奖励（Upgrade bonus）** | **明确否决**：破坏终端名次唯一目标，重演 `oversized93` 高本空壳坑 | **明确否决**：会诱发无脑瞎升本，扭曲价值头与长期信用分配 | **一致否决**：绝不加任何人工升本奖励 |
| **对手库升级方式（核心机制）** | 提高训练库到 `T3.5～T4.5`，先跑 100 轮门控观察 | **提出更优的「分段陡峭曲线（Piecewise Steepened Curves）」**：前期（1～8 回合）留在 `T1.75～T2.25` 保证活过升本空窗期，第 8～13 回合平滑升压到 `T4.0～T4.5` 杀死 1 本上限，同时保留原生 `T3.5/T4.0/T4.5` 与低档锚定 | **采纳 Codex 核心洞见**：用 `T4_greedy` 82.5% 前 8 回合暴毙数据反证——若把前 8 回合也整体拉到原生 T4/T5，反而会惩罚前期升本；分段陡峭曲线精准击中「前期敢花钱升本 + 后期必须靠高本才能赢」的动力学甜点 |
| **是否立刻调高全局熵系数（`entropy_coef`）** | 暂保持 `0.002`，避免破坏既有精修策略 | 建议先保持 `0.002` 或在 100 轮门控观测 `Upgr%` 是否自发抬头，不盲加全局熵 | **一致保守**：100 轮门控保持 `entropy_coef: 0.002`，仅在门控未抬头时作为备选 |
| **空商店 `Freeze` 空转修复** | 确认是真实无意义空转，直接从 `ActionFilter` 封堵 | 独立指出复盘中 9 连 `Freeze` 是纯噪音，支持用精确观测标志封堵且保持训练/考场一致 | **立即实施**：在 `action_filter.py` 用 `taverngym.layout()` 动态推导 `N_SHOP` 占位位，在 `no_refreeze=True` 下同步封堵空商店 `Freeze` |
| **`t_batch_pack` 单卡拖尾诊断** | 建议在 `episode_buffer.py` 拆分 `batch_pack_obs` vs `batch_pack_1d` 零成本定位大数组分配还是 1D 拷贝 | 同意先加细粒度子计时器采集实证，不做无依据的并发猜测 | **立即实施**：加入 `batch_pack_obs` / `batch_pack_1d` 子计时并进入 `metrics.jsonl` 与 `per_rank` 遥测 |

---

## 三、Stage 3 Phase 2 最终实施方案

1. **核心代码改造（本 PR，分支 `agy/s3-phase2`）**：
   - `src/autotavern_rl/action_filter.py`：新增基于 `taverngym.layout()` 的空商店 `Freeze` 封堵（与 `no_refreeze=True` 绑定，零 `ModelConfig` 变更、训练与外考天然一致）。
   - `src/autotavern_rl/rust_library.py` & `src/autotavern_rl/ppo_train.py`：`rust_library.rung_mix` 新增分段陡峭曲线支持（`{early_rung, late_rung, ramp_start_turn, ramp_end_turn, weight}`），各基础档位先独立几何外推再逐回合插值以避免 `T12→T15` 爬坡窗放大后期外推；`max_rung` 允许显式配置到 `5.0`（缺省仍安全锁死 `3.5`）。
   - `src/autotavern_rl/episode_buffer.py` & `src/autotavern_rl/ppo_train.py`：补齐 `batch_pack_obs` 与 `batch_pack_1d` 子计时器。
2. **两阶段执行节奏（均从 `s3_m3b_main_paper18m slim_step_00001300.pt` `--init-from` 起跑）**：
   - **门控验证（`configs/ppo_stage3_phase2_gate100.yaml`，100 轮 / 2,621 万决策 / 约 40 分钟）**：
     - 课程配比：`25%` 锚定（`10% T2.0 + 15% T3.25`）+ `50%` 分段陡峭（`25% T1.75→T4.0 @T8-13` + `25% T2.25→T4.5 @T8-13`）+ `20%` 原生高压（`10% T3.5 + 10% T4.0`）+ `5%` 原生天花板（`5% T4.5`）。
     - 验收门槛：① 第 10～12 回合平均酒馆等级明显抬升（目标突破 `2.5～2.8+` 本）；② `Upgr%` 从 `0.47%` 明显回升；③ 冻结 `T4 greedy` 优于 `6.53` 且 `T3` 不退化；④ `0` NaN、`0` KL 熔断、`0` Rust 报错。
   - **正式 9 小时 Phase 2 长训（`configs/ppo_stage3_phase2_main_paper18m.yaml`，1,250 轮 / 3.28 亿决策 / 约 8.8 小时）**：门控通过后直接开跑，冲刺冻结 `T4 < 4.5` 与真实 4～6 本大阵容。
