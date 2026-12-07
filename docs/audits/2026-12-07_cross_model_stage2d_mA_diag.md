# Double-Blind Cross-Model Review — Stage 2D Mechanism A Offline Diagnostics (`greedy` + `sample`, 128 Pairs T4)

- **Date**: 2026-12-07
- **Protocol**: `cross-model-review` (Step 1 blind commit -> Step 2 unguided Codex review -> Step 3 source verification -> Step 4 three-column synthesis).
- **Primary data**: `results/stage2d_diag/diag_move_undo_2c800_T4_summary.json` (`slim_step_00000800.pt`, `tier=T4`, `n=128` paired seeds on `SEEDSET_SELECT`, both `greedy` and `sample`).

## 1. 双方共识（独立收敛至同一数学等式，高置信度）
1. **否决 Stage 2D 机制 A（`no_immediate_move_undo`）的 100 轮双臂训练与高功效外评**：
   - 虽然 Turn 10/12 `move_undo` 在两种解码下大幅下降（greedy `-97.9% / -95.9%`；sample `-86.7% / -78.9%`），但核心效率指标 `decisions_per_game` 在两种解码下均未过 `-5%` 门（greedy `-4.06%` 且被 Turn 12 存活少了 8 局混淆；sample 反而 **`+5.72%`**），且 Turn 10 动作数几乎不动（`-0.16 / -0.15`）、Turn 12 存活局平均动作数双双上升（`+2.31 / +1.95`）。
2. **架构级根因（`src/autotavern_rl/model.py:343-353` + `src/autotavern_rl/eval_r1.py:211-215` 源码核实）**：
   - 在 14 组分层动作头 `_factor_logits` 中，每个合法动作组的组内 `log_softmax` 之和恒等于 `1`；只要 Move 组仍有任意合法目标（7 随从屏蔽 1–2 个逆换后仍剩约 40 个），Move 组在全局 softmax 中的总概率质量恒等于 `exp(u_M)`。
   - 因此在 `sample` 下删掉 1–2 个逆换目标对 `P(type = Move)` **100% 无效**（概率原封不动转移给其余 Move 目标），直到 `move_cap=6` 关掉整个 Move 组；在 `greedy` 下还会通过组内重归一化改变与其他动作类型的大小关系，产生替代换位。
3. **名次结论**：128 对下 greedy `+0.352 [-0.148, +0.836]`、sample `-0.453 [-1.023, +0.094]`，双双跨零且反号，不构成名次改善或确定性误伤证据。
4. **后续优先级**：在 37.0.2 上直接跳过机制 A，转向 **Stage 2D 机制 B（`75% T3.25 + 25% T3.75` 固定混合难度桌）** 专攻 T4 Turn 8->10 存活瓶颈；若未来需治理 Move 膨胀，只能通过收紧 `move_cap` 提前关闭 `has_legal`，而非继续叠加逆操作黑名单。

## 2. 经核实采纳（外审补齐）
1. **掩码进入 `_factor_logits` 的调用点核实**：回查 `src/autotavern_rl/eval_r1.py:211-215` 确认过滤后 `m_act` 直接传入 `model.act(batch, m_act, ...)`，使上述分层动作头不变式完全成立。
2. **机制 B 双臂对照口径**：采用同起点（`2C-800`）、同预算（100 轮 / 6.55M 决策）、同锚点（`kl_anchor=0.03`）的双臂匹配对照（`75% T3.25 + 25% T3.75` vs `100% T3.25`），以严格剥离单纯续训 100 轮的收益。

## 3. 经核实澄清（非代码 bug）
- **处理臂残余 `move_undo`（`0.04`–`0.19`）**：经回查 `src/autotavern_rl/diagnose.py::move_undo_count`，其按整回合全部 Move 序列计相邻反向对，而 `ActionFilter` 在两次 Move 中间发生 `Buy/Play/Refresh` 后会合法清空 `last_move`；因此残余值属于跨非 Move 操作的合法回调，并非过滤器漏洞。
