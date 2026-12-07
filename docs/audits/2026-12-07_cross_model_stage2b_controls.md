# Double-Blind Cross-Model Review — Stage 2B 18M Controls (Step 100 External Evals)

- **Date**: 2026-12-07
- **Protocol**: `cross-model-review` (Step 1 blind commit before calling Codex -> Step 2 unguided Codex review on raw numbers only -> Step 3 source/data verification -> Step 4 three-column synthesis).
- **Primary data**: `results/stage2b_controls/controls_summary.json` (step-100 R1 `n=512`/tier, 288-task R2 `network`, `n=256` tables R3 vs `HELD_OUT L-575`, plus 3-way paired R1 bootstrap CIs and paired R2 McNemar tests).

## 1. 双方共识（独立收敛，高置信度）
1. **100 轮下 PFSP 因果不可定论，且早期涨幅约半数来自低 LR 续训**：`run1_s100 - ctrl_4v4` 全部 10 项 R1 配对 95% CI 均跨零（T3 sample `-0.1758 [-0.4610, +0.1094]`，T4 greedy `-0.1797 [-0.4395, +0.0879]`，T2 sample `+0.1191 [-0.0450, +0.2812]`），R2 McNemar 亦不显著（Policy-Map `5/3, p=0.7266`；Value-Rank `19/22, p=0.7552`）。因前 100 轮 PFSP 池仅覆盖 `{init, it50}`（`pfsp_vs_init ≈ 0.55–0.56`），100 轮不足以检验 PFSP 中长期防遗忘与强度爬坡价值，而 `ctrl_4v4` 相对 `L-600` 的显著进步（T3 `3.68 -> 3.48`、R3 桌均差 `-0.64`）说明首 100 轮收益有相当部分来自 4 卡低 LR（`7.5e-5`）续训。
2. **Stage 2D 两臂保留 `kl_anchor=0.03 (hold=25, end=100)`**：无 anchor 虽在 100 轮内 `0` KL abort 且 R1 greedy 持平（T3 `0.0000`、T4 `+0.0020`），但 R2 最低（`27.42%` vs `30.17% / 30.99%`，Policy-Map 对 `run1_s100` `0/4, p=0.1250`），无充分证据移除 anchor；两臂同保留 anchor 可保证 Stage 2D 唯一变量为 `no_immediate_move_undo`。
3. **R3 保守分排序受顺序方差与参照波动影响，不可单看 margin**：三臂 R3 保守分差值排名（`no_anchor +7.06 > ctrl_4v4 +6.15 > run1 +4.85`）与候选者自身 R3 平均名次（`run1 3.055` 略优 vs 另两组 `3.082`）相反，且参照 `L-575` 自身保守分波动 `0.44`（`23.36 -> 22.92`）。核验 256 桌逐桌配对差（`cand - L-575`）后确认三臂分别为 `-0.59 [-0.84, -0.35]`、`-0.64 [-0.89, -0.38]`、`-0.69 [-0.95, -0.43]`，统计完全不可分。
4. **Stage 2D-A 的 `95% CI 上界 ≤ +0.15` 非劣门在 `n=512` 严重欠功效**：实测 T3/T4 greedy 配对 95% CI 半宽约 `±0.26–0.30`（单对标准差 `s ≈ 3.05–3.42`）；真实零差时，每层 `n=512` 通过 `上界 ≤ +0.15` 的概率仅约 `17%–20%`。`128` 对离线诊断只适合验效率与排查灾难性退化，不能验证 `+0.15` 精密非劣。
5. **T2 sample `no_anchor - 4v4 = +0.1914 [+0.0195, +0.3672]` 需谨慎看待**：该项是 30 个配对检验中唯一排除零的一项，且同层 greedy 为 `-0.0410 [-0.2012, +0.1172]`，未做多重比较校正，应列为待复核线索而非定论。

## 2. 经核实采纳（外审补齐盲区，附源码/数据核验）
1. **效率门必须防「多步替代逆换」与「提前淘汰假省步」**：仅统计被屏蔽的立即逆换下降接近 100% 只证明过滤器生效；必须在 128 对离线诊断与 100 轮外考中同步核查总 `move_undo`（含多步循环）、各回合存活数 `n_alive_obs` 及整局 `decisions_per_game`，并记录相同总决策预算下两臂实际完成的完整对局数差异（省 5% 决策约多跑 5.26% 对局）。
2. **KL Anchor 在过滤后动作集合上重新归一化**：经核查 `src/autotavern_rl/ppo_train.py:615`（`ref_logits, _, _ = ref_model(mb_obs, mb_mask)`）与 `tests/test_stage2d_move_undo.py` 实测（`first_mb_ratio_max_err < 1e-4`, `kl_anchor_total < 1e-4`），当前代码已天然满足在 rollout 保存的同一 filtered mask 上对策略与锚点共同归一化，无零概率 KL 失真风险。

## 3. 经核实驳回或保留分歧（附证据，交 Koro 拍板）
1. **【源码/数据澄清，非口径 bug】R2 报告准确率与微平均差异**：外审指出 `run1_s100` 报告 `30.17% / 46.46%` 与 `(25+44)/232 = 29.74%`、`(25+44+56)/288 = 43.40%` 不一致。经回查 `r2_network.json` 验证：`decision_accuracy = 0.301658` 精确等于 23 个决策场景的 **scenario-macro 均值**，`full_play_accuracy = 0.464605` 精确等于 30 场景 macro 均值，`micro_full_play_accuracy = 0.434028 == (25+44+56)/288`（因 `N1/N2` 含 29/27 题而其余场景多为 8 题）。口径一致且可复算，无需改代码，仅在报告中注明 macro vs micro。
2. **【保留分歧，交 Koro 拍板】Stage 2D-A 终审评估样本量取舍**：
   - **Codex 建议**：若坚持「T3 与 T4 双层 95% CI 上界均 `≤ +0.15`」且达到 ≥80% 联合功效，需扩至每层约 **5,500 对**（双臂 × 双层 ≈ 22,000 局）。
   - **我方建议（省算力方案）**：37.0.2 已落后线上 37.2 Season 15，为单组 100 轮限额机制实验投入 22,000 局外考性价比偏低；建议沿用既有 `n=512` 对外考，将名次门校准为**两段判定**（点估计不劣于 `+0.10` 且 95% CI 下界 `< 0`、上界 `≤ +0.35`；仅当点估计落入 `[+0.10, +0.25]` 灰区时再追加 `n=1,024` 对复验）。
