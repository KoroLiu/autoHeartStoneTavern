# Codex 红队代码审阅记录：Stage 3 Phase 2 核心训练改造（`agy/s3-phase2`）

- **日期**：2026-12-09
- **审阅模型**：本地 OpenAI `codex` CLI（`gpt-6.2-astra`，`sandbox=read-only`，`--ephemeral`）
- **审阅范围**：`src/autotavern_rl/{action_filter.py,rust_library.py,episode_buffer.py,ppo_train.py}`、`configs/ppo_stage3_phase2_{gate100,main_paper18m}.yaml`、`tests/{test_factored_head_and_filter.py,test_stage3_phase2.py}`
- **审阅轮次**：1 轮（遵守 `AGENTS.md` §4 单轮默认规则；0 条 P0，2 条 P1 全部结构化修完并补单测回归）

---

## 一、Round 1 发现清单与处置闭环

| 级别 | 发现摘要（Codex 原点位） | 核验结论 | 处置与单测验证 |
|---|---|---|---|
| **P0** | 无（`0` 条训练正确性、DDP 死锁、数据丢失或密钥泄露问题） | 确认 | — |
| **P1 #1** | `rust_rung_mix_equal` 对二次归一化后的权重使用浮点 `==` 比较；原始权重 `[1, 9]` 第一次归一为 `0.09999999999999999`、从 checkpoint `--resume` 再归一为 `0.1`，导致相同配置误报 `rung_mix mismatch`（`rust_library.py` / `ppo_train.py`） | **真实 Bug** | **已修**：`rust_rung_mix_equal` 对曲线结构参数（`kind`、各 `rung`、起止回合）保持严格 `==`，对归一化权重改用 `math.isclose(..., rel_tol=1e-9, abs_tol=1e-12)`；在 `test_stage3_phase2.py` 补 `[1, 9]` 新字典与旧二元组双重往返单测 |
| **P1 #2** | 分段曲线未校验 `ramp_end_turn <= late`，若误填 `ramp_end_turn > late`（如 `130 > 20`）会静默全程达不到 `late_rung`（`rust_library.py` / `ppo_train.py`） | **真实 Bug** | **已修**：在 `_validate_rust_library` 与 `build_piecewise_rung_curve` 双端增加 `ramp_end_turn <= late`（`target_max_turn`）硬校验并报出清晰错误；补双端单测回归 |
| **P2 #1** | 空商店实机测试只对比 `_shop_present_layout()` 自身计出的 `n_present`，建议同时用 `env.save(0)` 独立核对商店长度 | 采纳加强 | **已补**：在 `test_action_filter_empty_shop_freeze_live_37_2_env` 增加 `len(json.loads(env.save(0))["game"]["players"][0]["shop"]) == n_present` 与 `== 0` 独立断言 |
| **P2 #2** | 非等比例增长的多档曲线上，`build_piecewise_rung_curve` 的 `t >= ramp_end_turn` 末段外推顺序应与常量 `late_rung` 完全一致 | 采纳加强 | **已修并补测**：`t >= ramp_end_turn` 直接使用 `extrapolate_curve_turns(interpolate_tier_curve(curves, late_rung), target_max_turn)`，并在单测构造 T4/T5 末段斜率不同的曲线核对 `rel=1e-9` 一致 |
| **P2 #3** | 建议在单测里直接解码 `spec["pools"][*]["cum_bits"]` 验证单调与末项 `1.0` IEEE-754 位值 | 采纳加强 | **已补**：在 `test_piecewise_rust_library_compile_verify_and_ppo_resume` 增加 `cum_bits` 解码与 `_ONE_F64_BITS` 断言 |
| **P2 #4** | `gate100` YAML 设置 `eval_every_iters: 0`，建议在注释写明第 100 轮冻结评测入口 | 采纳加强 | **已补**：在 `configs/ppo_stage3_phase2_gate100.yaml` 增加 Plan B 冻结外考命令注释 |

---

## 二、最终结论

- Round 1 **P0 = 0**，全部 **2 条 P1** 与 **4 条 P2** 已当场结构化修毕并全部补入自动化回归单测（`tests/test_stage3_phase2.py`），修复后全仓 `pytest` 全绿通过。
