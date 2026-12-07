# Cross-Model Synthesis Audit — Stage 2D Mechanism B (`mix325_375` vs `ctrl325` vs `2C-800`)

- **Date**: 2026-12-07
- **Protocol**: `cross-model-review` (Step 1 blind commit prior to external call -> Step 2 unguided local Codex CLI review strictly from neutral raw metrics -> Step 3 source/data verification -> Step 4 three-column synthesis).
- **Primary Data**: `results/stage2d_mB/stage2d_mB_summary.json` (100-iter 4-GPU training telemetry + frozen `SEEDSET_SELECT` R1 `n=512`/tier `T0..T4 × sample/greedy`, 288-task R2 `network`, 256-table R3 vs held-out `{L-575, S-200, rung1_v2-875}`, 100% SHA-256 config parity across all 3 arms).

---

## 0. Verified Headline Table (`SEEDSET_SELECT`, `n=512`/tier R1, 288-task R2, 256-table R3)

| Metric | `2C-800` (Parent) | `ctrl325` (`100% T3.25`) | `mix325_375` (`75% T3.25 + 25% T3.75`) | Paired `mix − ctrl` | Paired `mix − 2C-800` |
|---|---:|---:|---:|---|---|
| **R1 T3 greedy** | `2.229` | `2.238` | `2.230` | `-0.008 [-0.231, +0.213]` | `+0.002 [-0.232, +0.244]` |
| **R1 T3 sample** | `2.350` | `2.332` | `2.238` | `-0.094 [-0.332, +0.141]` | `-0.111 [-0.356, +0.129]` |
| **R1 T4 greedy (Top4)** | **`5.092` (`41.6%`)** | `5.184` (`39.1%`) | `5.283` (`38.1%`) | `+0.100 [-0.227, +0.414]` | `+0.191 [-0.104, +0.492]` |
| **R1 T4 sample (Top4)** | `5.252` (`38.9%`) | `5.324` (`35.5%`) | `5.242` (`39.3%`) | `-0.082 [-0.398, +0.232]` | `-0.010 [-0.322, +0.305]` |
| **T4 Turn-10 alive (g / s)** | `311` / `292` | `300` / `299` | `300` / `288` | `0` / `-11` | `-11` / `-4` |
| **R2 Dec% / Full% / Micro%** | **`37.46%` / `52.05%` / `49.31%`** | `36.41%` / `51.25%` / `49.31%` | `34.63%` / `49.88%` / `47.57%` | McNemar `13/18`, `p=0.473` | McNemar `7/12`, `p=0.359` |
| **R3 cand mean / vs `L-575`** | `2.479` / **`-1.709`** | `2.449` / `-1.490` | **`2.424`** / `-1.633` | `-0.025 [-0.182, +0.131]` | `-0.055 [-0.213, +0.104]` |

- **Training telemetry parity (all 100 iters, 6,553,600 aligned decisions/arm)**: Exact single-variable manifest diff (only `mix_library_rung_mix` and `mix_library_initial_rung`); `non_exact_iters = 0` (`mix`: `9,600` T3.25 + `3,200` T3.75; `ctrl`: `12,800` T3.25); `max_first_mb_ratio_err <= 9.54e-6`; `0` NaN, `0` KL abort, `0` inject_fail, `0` empty_fallback.

---

## 1. 双方共识（独立收敛，高置信度）

1. **结束 37.0.2 阶段实验，跳过高功效 `SEEDSET_ACCEPT` 追加考，也不延长同配方 37.0.2 训练，全面转入 Stage 3（37.2）**：
   - `mix325_375` 在主目标（T4 名次与第 8–10 回合存活、T3 名次、R2、R3）上相对 `ctrl325` 和 `2C-800` 均无一致且显著的增益（全部 4 项 T3/T4 配对 95% CI 跨零，且 T4 greedy `+0.100` 与 sample `-0.082` 方向相反）。仅 `T0_sample` 名义显著（`-0.0625 [-0.1250, -0.0020]`），属多重比较下的边际项。
   - 按实测配对标准差（`T3_sample sd = 2.763`，`T4_sample sd = 3.675`，80% 功效双侧 5%）计算，每层最小可检出差值为 `n=512 -> 0.34 / 0.45`、`n=2,048 -> 0.17 / 0.23`、`n=5,500 -> 0.10 / 0.14`。即便追加至每层 `5,500` 对，也难以检出当前 `T4_sample` 的 `0.082`（vs `ctrl`）或 `0.010`（vs `2C-800`），且无法解决单训练种子与 greedy/R2 反向问题。
2. **冻结 `2C-800`（`stage2c_run1_paper18m slim_step_00000800.pt`）作为 37.0.2 唯一官方基线**：
   - 保持全项目最高 R2（`37.46%` decision / `52.05%` full-play / `57/152` `value_rank`）、最佳 T4 greedy（`5.092`，第 10/12 回合存活 `311/239`）与最佳 R3 对 `L-575` 桌差（`-1.709`）。
3. **行为漂移方向明确：引入 25% T3.75 高压桌使策略在中后期「更晚升本」**：
   - 第 12 回合 `mix − ctrl` 酒馆等级在 T3/T4 全部四格一致为负（`T3_greedy -0.073`、`T3_sample -0.073`、`T4_greedy -0.155`、`T4_sample -0.098`），整体停留在 `3.15–3.45` 本区间，未能自然涌现 5–6 本后期膨胀打法。
4. **训练期 PFSP 胜率不可替代外部冻结考场**：`mix` 训练末期对 `init` 的 PFSP 胜率略高（`51.75%` vs `49.26%`），但在冻结三把尺子上未转化为净收益。

---

## 2. 经核实采纳（外审补充/修正我方盲区，已逐条回原数据核验）

1. **修正我方初判的「四组场面全更高」与幸存者偏差**：
   - 回查 `r1_t3_t4_turn_diag` 确认：第 12 回合 `T4_sample` 中 `mix` 的 `board_stats` 为 `1402.3`，低于 `ctrl` 的 `1441.3`（`-39.0`）；仅其余三格为正（`+65.3` / `+83.2` / `+22.0`）。此外第 10/12 回合统计均为幸存者条件均值，不能仅凭均值断言晚升本直接导致淘汰。
2. **`mix` 在 `T4_sample` 相对 `ctrl` 的 `-0.082` 主要是补回 `ctrl` 相对父模型的退步**：
   - 原数据：`2C-800 = 5.252`，`ctrl325 = 5.324`（`+0.072`），`mix325_375 = 5.242`（相对 `2C-800` 仅 `-0.010`）。
3. **R2 细项分解与 `step_50` PFSP 不可跨臂横比**：
   - 核实 `r2_mcnemar`：`mix` 相对 `2C-800` 净少 5 题（`137` vs `142`）**全部来自 `value_rank`（`52` vs `57`）**，`policy_map` 持平（`29` vs `29`）；`ctrl` 相对 `2C-800` 持平（`142` vs `142`），由 `policy_map +3`（`32` vs `29`）与 `value_rank -3`（`54` vs `57`）抵消。同时两臂各自生成的 `step_50` 快照不同，不能跨臂横比胜率。
4. **下一轮机制实验预先锁定主指标与多训练种子复现**：新机制如出现可改变基线选择的收益，先用独立训练种子复现，再决定是否投入高功效 `ACCEPT`。

---

## 3. 经核实保留边界（附架构核验依据）

- **Codex 建议「迁移 37.2 后直接测同一冻结 `2C-800` 策略在 37.2 上的起点」需设架构边界**：
  - 经核验 `PrentendYan/taverngym-37.2` 源码：`obs.rs` / `actions.rs` 虽保留了 12-bit 关键字与 245 动作布局，但 37.2 轮换了饰品/暗月赠礼、启用了时空扭曲酒馆（253 张新牌）及新随从/任务机制，且 `2C-800` 的 `text_emb` 全为 0、强耦合于 37.0.2 卡表 ID。
  - **采纳**：用 37.0.2 与 37.2 共有的固定状态、动作和战斗种子做引擎规则/结算回归验证；
  - **不强求**：不把不识字的 37.0.2 权重硬搬到 37.2 当作有效零样本起点，而是直接在 37.2 底座上启用真实卡牌文本嵌入（`text_emb`）与新一代高吞吐配方。
