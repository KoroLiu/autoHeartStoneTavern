# Stage 2A 基线复评与耗时剖析结果目录

本目录用于存放 Stage 2A 正式复评与耗时剖析的**小汇总 JSON**（进 Git，供复查、回归对比与 Stage 2B/2C 设计轮引用）。

## 哪些文件进本目录，哪些不进

- **放进本目录（进 Git）**：
  - 各基线的评估汇总：`manifest.json`、`summary.json`、`r1_<tier>_<decoding>.json`、`r2_<mode>.json`、`r3.json`；
  - 耗时剖析汇总：`profile_small/profile_summary.json`、`profile_paper18m/profile_summary.json`。
- **绝不进 Git（留在 VPS 与本机 `<LOCAL_DATA_ROOT>/runs/`）**：
  - 逐局/逐题/逐桌大明细：`*_games.jsonl`、`*_items.jsonl`、`*_tables.jsonl`；
  - Chrome trace：`trace.json`；
  - 模型权重：`*.pt`；
  - 任何原始 Firestone 数据或回放。

## 基线模型清单与口径

| 标签 | 来源 Run 与步数 | 架构 | 归档 `TavernBench` `decision_accuracy`（R2 `network` 零误差核对基准） |
|---|---|---|---|
| `S-200` | `small_factored_v1` / `ckpt_step_00000200.pt` | `small`（约 3M, factored） | `0.373879`（`results/small_factored_v1/eval.json`） |
| `L-575` | `paper18m_stage1` / `ckpt_step_00000575.pt` | `paper`（约 18M, factored, zero `text_emb`） | —（作为 R3 `HELD_OUT` 验收参照） |
| `L-600` | `paper18m_stage1` / `ckpt_step_00000600.pt` | `paper`（约 18M, factored, zero `text_emb`） | `0.325330`（`results/paper18m_stage1/eval.json`） |
| `rung1_v2-875` | `rung1_small_v2` / `ckpt_step_00000875.pt` | `small`（约 3M, flat 245） | —（作为 R3 `HELD_OUT` 历史对照） |

固定评估协议（见 `docs/superpowers/specs/2026-12-05-stage2-foundation-design.md` §5.1 与 `docs/runbooks/stage2a-node01.md` 步骤 ⑥ 到 ⑧）：
- **模拟器版本**：`TavernGym` 37.0.2（`37.0.2.256589`）。
- **种子集**：`SEEDSET_ACCEPT = 30_000`（验收集，不用于选模）。
- **R1**：`R1-v0`（`curve_source = sim_bot_relative`，`T0` 到 `T4`，每档 512 局，主口径 `sample` + 参考口径 `greedy`，复用 node01 已有 `$AUTOTAVERN_ROOT/data/r1v0/`）。
- **R2**：完整 288 题 TavernBench，`network` 与 `lookahead`（256 次战斗预演）分开报告，三项（`policy_map`、`value_rank`、`engine_combat`）拆分出分并显式标记 `fallback`。
- **R3**：由 `L-600_accept` 搭配 `$AUTOTAVERN_ROOT/data/r3_pool/`（`S-200`、`L-575`、`rung1_v2-875`）一次性跑 256 桌同桌互打，用 OpenSkill Plackett-Luce 产出全局排行与对 `HELD_OUT` 的保守分（μ−3σ）差值。
- **耗时剖析**：`small` 与 `paper` 18M 各在 2 卡 DDP 下跑 `scripts/profile_iter.py --iters 3`（第 2 到 3 轮为稳态统计，另附 1 轮 `torch.profiler` 热点算子表）。

## 预期目录结构（node01 跑完并拉回后填充）

```text
results/stage2a_baselines/
  README.md
  L-600_accept/
    manifest.json
    summary.json
    r1_T{0..4}_{sample,greedy}.json
    r2_{network,lookahead}.json
    r3.json
  L-575_accept/
    manifest.json
    summary.json
    r1_T{0..4}_{sample,greedy}.json
    r2_{network,lookahead}.json
  S-200_accept/
    manifest.json
    summary.json
    r1_T{0..4}_{sample,greedy}.json
    r2_{network,lookahead}.json
  rung1_v2-875_accept/
    manifest.json
    summary.json
    r1_T{0..4}_{sample,greedy}.json
    r2_{network,lookahead}.json
  profile_small/
    profile_summary.json
  profile_paper18m/
    profile_summary.json
```

## 状态

- **已入库（2026-12-05）**：共 59 份小汇总 JSON（合计约 855 KiB），大明细 `*.jsonl` 与 `trace.json` 保留在 VPS 与 `<LOCAL_DATA_ROOT>/runs/`。
- **零偏差校验通过**：`S-200`（`0.373879032706`）与 `L-600`（`0.325330390360`）在 R2 `network` 口径下的 `decision_accuracy` 与 Stage 1 归档 `results/*/eval.json` 差值均为 `0.00e+00`，全部 20,480 局 R1 与 256 桌 R3 零截断、零注入失败、零回退作答。
- 完整基线表（含样本量、95% 置信区间与 2 卡剖析数据）已写入 `docs/EXPERIMENT_LOG.md` Section 5。
