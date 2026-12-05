# Stage 2B 训练机制与并行消融实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不破坏 Stage 2A 全部不变量的前提下，实现 Stage 2B 核心训练机制（FP32-head `amp_bf16` 修正与基准、`--init-from L-600` + LR warmup、masked-245 forward KL Anchor、PFSP 快照对手池与 `2/4/2/0` 多角色席位混合器、精确每轮对齐预算上限）以及配套消融配置与 2C 建库前置核查，在 node01 上启动 18M 主线 Run 1 与并行副卡消融。

**Architecture:** 新逻辑集中在单一职责模块（`src/autotavern_rl/opponent_pool.py`、`scripts/diagnose_r2.py`、`scripts/bench_precision.py`、`scripts/audit_library.py`）；对训练核心（`model.py`、`ppo_train.py`、`episode_buffer.py`）只做精确、可独立单测的扩展，保留全部 Stage 1 / 2A 回归测试零破坏。Stage 2C 的 3 席校准库注入控制器与特权 Critic / BGE 文本消融代码待 2B 先导与前置消融出结果后另开子计划，本计划只做好 2C 建库前的只读状态完整度核查。

**Tech Stack:** Python 3 / PyTorch 2.x DDP (`nccl`/`gloo`) / `taverngym 37.0.2.256589` / `openskill>=5` / `pynvml` / `pytest`。

**Spec:** `docs/superpowers/specs/2026-12-05-stage2-foundation-design.md`（§2.2、§5.1、§5.5 `v2`、§8 第 7 条）与 `docs/audits/2026-12-05_codex_stage2b_research_design.md`（Codex `xhigh` 科研设计轮原文）。

## 里程碑、审阅与合并

| 里程碑 | 任务 | 合并后在 node01 上做 | 审阅 |
|---|---|---|---|
| **B1** | 1, 2, 3 | ① 跑 0 成本 R2 双读数诊断（约 5 分钟）；② 跑 18M `fp32/amp_bf16 × eager/compile` 四格基准（约 0.8 双卡小时） | Codex（≤ 2 轮） |
| **B2** | 4, 5, 6 | 跑 20 轮 2B smoke（`--init-from L-600` + `2/4/2/0` + KL Anchor + warmup），核对零更新校验与新遥测键 | Codex（≤ 2 轮，训练核心必审） |
| **B3** | 7, 8 | ① 跑 `audit_library.py` 检查现有库隐藏 counter 与多样性；② 启动 18M 2B Run 1（400 iter）+ 副卡排队跑 `small λ=1.0` / `type_only` / 18M 对照 | Codex（≤ 2 轮） |

- **执行与审阅**：Antigravity 按 TDD 逐任务实现并小步提交；每个里程碑结束跑全仓 `pytest -v` + 隐私扫描为零，再由 Codex（`gpt-6.2-astra`，`high`）做只读红队复审（上限 2 轮，P0/P1 阻塞，P2 记 `docs/backlog.md`），推送独立 `agy/*` 分支开 PR 到 `main`，由 Koro 合并。
- **给 Koro 的命令**：一律直接写在对话里，使用 `docs/HANDOFF.md` §4 的 node01 模板并写明成功标志。

## Global Constraints

- 独立工作树与分支：每个里程碑从最新 `origin/main` 在执行者自己的独立工作树拉 `agy/stage2b-<里程碑>`。
- 全仓测试：`conda` 环境 `autoHeartStoneTavern`，`PYTHONPATH=<repo>/src`，`AUTOTAVERN_BENCH_ROOT=<AutoTavern>/tavernbench`，`pytest -v` 全绿（不跳过 DDP 与数值一致性测试）。
- 核心不变量（`AGENTS.md` §3）：`factored: true` + `ActionFilter(move_cap=6, no_refreeze=True, cancel_cap=2)`，`record()` 仅在 `env.step()` 后对未被拒动作调用；首 minibatch `max|ratio−1| < 1e-4`；所有对齐裁样统一用按迭代播种的 `keep_idx` 均匀抽样，严禁前缀切片；三道 rollout 保险丝全程保留。
- 留出集绝对隔离：`HELD_OUT = ("S-200", "L-575", "rung1_v2-875")` 及其文件 sha256 严禁进入 PFSP 对手池或 2C 训练库。
- 隐私与合规：仓库零用户名、本机路径、IP、令牌；模拟器固定 `37.0.2.256589`；不改已冻结的 `R1-v0` 曲线与历史评估结果。
- 用卡规矩：node01 主线固定 2 卡 + 副任务最多 2 卡（合计 ≤ 4 卡），30 秒连续两次空闲确认；复用现有 conda 环境。

## Review Focus

1. **KL Anchor 直接用未归一化的 `masked_logits`**：`model.py:325-348` 返回的 `type_logit` 未经全局归一化，直接代入 KL 会得到错误或负值 → 必须在全部 245 个合法动作上先做 masked `F.log_softmax`，并在单测里断言全分布 KL 与 `type_kl + Σ_g p_ref(g) target_kl(g)` 误差 `< 1e-5` 且非负（测试放 Task 5）。
2. **AMP BF16 下 head 矩阵乘误入 BF16 或低 LR 舍入吞更新（`arXiv:2610.41073`）**：`ppo_train.py` 把整个 `model()` 包在 `autocast(bfloat16)` 里会导致 4 个 head 用 BF16 运算 → `model.py` 的 4 个 head 必须显式包进 `autocast(enabled=False)` 且输入先 `.float()`；基准脚本必须监控 master 参数变化与 cast-to-BF16 后参数变化比例（测试放 Task 2）。
3. **冻结快照席的数据混入 `RolloutBatch` 或 `HELD_OUT` 混入 PFSP 池**：多角色席位混合器若把非 learner 席轨迹塞进 `RolloutBatch` 会严重污染 on-policy 梯度；若按改名后的文件绕过 `HELD_OUT` 名称检查会造成训考泄漏 → 必须按 learner 席位掩码严格过滤轨迹，且 `OpponentPool` 同时拦截 `HELD_OUT` 名称与已知 `HELD_OUT` 权重哈希（测试放 Task 6）。
4. **`--init-from` 静默覆盖已有断点或加载旧优化器状态**：同时存在旧 checkpoint 与 `--init-from` 时若静默忽略或混用 optimizer 会毁掉训练 → 明确规定 `--init-from` 仅在无 `--resume` 断点时加载模型权重与 buffer、重置 AdamW 与 `start_iter=0`、校验 `text_emb` 并把 `init_from_sha256` 写入 `run_manifest.json`（测试放 Task 4）。
5. **DDP 下各 rank 采样不同数量 learner 样本或对 `max_aligned_decisions_per_iter` 做前缀裁切**：不同波次完成顺序下前缀裁切会系统性丢弃第 1/2 名长局 → `max_aligned_decisions_per_iter` 必须在 `all_reduce(MIN)` 之后截断 `aligned_len`，并复用按 `iteration` 播种的 `keep_idx` 均匀随机抽样（测试放 Task 3）。

---

## File Structure

| 文件 | 职责 | 新建/修改 | 里程碑 |
|---|---|---|---|
| `src/autotavern_rl/eval_r1.py` | 补齐 `move_undo`、`sell_rate` 逐回合诊断与 EndTurn 被拒去重 | 修改 | B1 |
| `scripts/diagnose_r2.py` | 0 训练成本 R2 `scalar` vs `placement` 双读数对比 + `E3`/`N1`/`N2` 逐题归因 | 新建 | B1 |
| `src/autotavern_rl/model.py` | 4 个 head 显式 `autocast(enabled=False)` 严格 FP32 运算 | 修改 | B1 |
| `scripts/bench_precision.py` | 18M `fp32/amp_bf16 × eager/compile` 四格基准 + 数值门 + BF16 舍入监控 | 新建 | B1 |
| `src/autotavern_rl/stats.py` | 新增 `SEEDSET_FINAL = 50_000` 终审种子集常量 | 修改 | B1 |
| `src/autotavern_rl/ppo_train.py` | `max_aligned_decisions_per_iter`、`--init-from`、LR warmup、masked-245 KL Anchor、对手混合器接线 | 修改 | B1 / B2 |
| `src/autotavern_rl/opponent_pool.py` | PFSP 历史快照池（胜率滑动窗、`(1-p)^2`/均匀/最新采样、池上限 12 与克制者保护、`HELD_OUT` 名称与哈希隔离） | 新建 | B2 |
| `src/autotavern_rl/episode_buffer.py` | 多角色席位混合器（learner + 按权重哈希合批推理的冻结快照 + bots；仅 learner 轨迹进 `RolloutBatch`；独立吞吐与快照推理计时） | 修改 | B2 |
| `configs/ppo_stage2b_*.yaml` + `docs/runbooks/stage2b-node01.md` | 2B Run 1、18M 对照、small 消融配置与 node01 操作手册 | 新建 | B3 |
| `scripts/audit_library.py` | 2C 建库前置只读核查：隐藏 counter 往返一致性、来源桌隔离、有效唯一阵容数 $1/\sum p_i^2$ | 新建 | B3 |

---

## Milestone B1：前置零成本诊断、FP32 Head 修正与对齐预算（Tasks 1–3）

### Task 1: 补齐 R1 `move_undo`/`sell_rate` 诊断与 R2 双读数归因脚本

**Files:**
- Modify: `src/autotavern_rl/eval_r1.py:196-230`
- Create: `scripts/diagnose_r2.py`
- Test: `tests/test_eval_r1.py`（追加）、`tests/test_diagnose_r2.py`（新建）

**Interfaces:**
- Consumes: `diagnose.move_undo_count`, `diagnose.TurnStatsAccumulator.add`, `eval_bench.evaluate_tavernbench(..., value_readout="placement"|"scalar")`, `arena.load_policy`
- Produces:
  - `eval_r1._GameLoop`：记录每回合未被拒的 Move `(from, to)`、该回合是否曾有合法 Sell（`m_act[j, 16:23].any()`）与是否执行成功 Sell；`EndTurn` 快照暂存，在 `env.step()` 确认 `~rejected[s]` 后才提交 `self.diag.add(..., move_undo=..., sell_opportunity=..., sold=...)`（同时关闭 backlog P2 #16）。
  - `python scripts/diagnose_r2.py --ckpts S-200=...,L-600=... --out <dir> [--bench-root ...] [--max-per-scenario ...]`：对每个 checkpoint 跑 `value_readout="scalar"` 与 `"placement"`，输出 `r2_dual_readout.json`（含 Value-Rank 命中数对比、`E3` 逐题候选状态与得分、`N1`/`N2` 逐题多动作映射统计）。

- [ ] **Step 1: 写失败测试**
  - 在 `tests/test_eval_r1.py` 新增 `test_r1_diag_populates_move_undo_and_sell_rate`：跑 4 局 T0，断言至少一个回合里 `move_undo` 与 `sell_rate` 不再为 `None`（当有合法 Sell 机会时 `sell_rate` 为 `[0, 1]` 浮点）。
  - 在 `tests/test_diagnose_r2.py` 新增 `test_diagnose_r2_compares_scalar_and_placement_readouts`：用 `tiny_model` 存临时 checkpoint，`max_per_scenario=1` 跑 `diagnose_r2.main`，断言产出 `r2_dual_readout.json`，含 `scalar`、`placement`、`e3_items`、`policy_map_items`。
- [ ] **Step 2: 运行确认失败**
  - Run: `pytest tests/test_eval_r1.py -k move_undo -v` 与 `pytest tests/test_diagnose_r2.py -v` → FAIL
- [ ] **Step 3: 实现 `eval_r1.py` 诊断接线与 `scripts/diagnose_r2.py`**
  - `eval_r1.py` 中对每槽维护 `turn_moves: list[tuple[int, int]]`、`turn_sell_opp: bool`、`turn_sold: bool`、`pending_end_snap: dict | None`；`env.step` 后对未被拒动作更新 Move/Sell 记录，若 `a == 0` 且未被拒则提交 `pending_end_snap` 并重置本回合缓存。
- [ ] **Step 4: 运行确认通过**
  - Run: `pytest tests/test_eval_r1.py tests/test_diagnose_r2.py -v` → PASS
- [ ] **Step 5: 提交**
  - `git commit -m "feat(eval): wire R1 move_undo/sell_rate diagnostics and R2 dual-readout script"`

---

### Task 2: `model.py` FP32 Head 隔离与 18M 四格精度基准 `scripts/bench_precision.py`

**Files:**
- Modify: `src/autotavern_rl/model.py:275-323`
- Create: `scripts/bench_precision.py`
- Test: `tests/test_precision_and_heads.py`（新建）

**Interfaces:**
- Consumes: `EntityTransformerPolicy`, `ppo_train.ppo_update_step`, `episode_buffer.collect_complete_episodes`, `provenance.build_manifest`
- Produces:
  - `EntityTransformerPolicy.forward`：第 276 到 322 行（`g_tok` 切片后全部 4 类 head 线性层、einsum、`action_type_head`、`_factor_logits`、`value_head`、`placement_head`）显式运行在 `with torch.amp.autocast(device_type=x.device.type, enabled=False):` 内且先将 `x = x.float()`，保证仅 Transformer trunk（`_encode_tokens` + `blocks` + `final_norm`）在 `amp_bf16` 下走 BF16。
  - `compute_bf16_rounding_stats(params_before: dict[str, torch.Tensor], model: nn.Module) -> dict[str, float]`：计算一次更新后 FP32 master 参数变化比例 `frac_master_changed` 与转 BF16 后变化比例 `frac_bf16_changed`（监控 `arXiv:2610.41073` 低 LR 舍入吞更新）。
  - `python scripts/bench_precision.py --model-cfg ... --train-cfg ... --iters 30 --out <dir> [--cells fp32_eager,fp32_compile,bf16_eager,bf16_compile] [--push-run ...]`：在相同初始权重与固定测试批上，测各格稳态 `aligned_samples_per_sec`、冷启动前 5 轮耗时、`first_mb_ratio_max_err`、相对 FP32 的固定批平均/P99 KL 分布差、BF16 舍入统计，输出 `precision_bench.json` 并判数值门通过与否。

- [ ] **Step 1: 写失败测试**（`tests/test_precision_and_heads.py`）
  - `test_heads_execute_in_fp32_under_bf16_autocast`：在 `torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16)` 下给 `value_head`、`action_type_head`、`global_action_head`、`placement_head` 挂 forward pre-hook，断言输入张量 dtype 均为 `torch.float32`（改动前必为 `bfloat16` → FAIL！）。
  - `test_bf16_rounding_stats_detects_swallowed_tiny_step`：对权重做 `1e-6` 级别更新（小于 BF16 ULP），断言 `frac_master_changed == 1.0` 且 `frac_bf16_changed < 0.05`；做 `1e-2` 级别更新时两者均接近 `1.0`。
  - `test_bench_precision_cpu_tiny_runs_fp32_cell`：CPU 上对 tiny 配置跑 `--cells fp32_eager --iters 2`，断言产出 `precision_bench.json` 且含 `cells.fp32_eager.aligned_samples_per_sec`、`parity_gate_passed`、`manifest`。
- [ ] **Step 2: 运行确认失败**
  - Run: `pytest tests/test_precision_and_heads.py -v` → FAIL
- [ ] **Step 3: 实现 `model.py` FP32 head 隔离与 `scripts/bench_precision.py`**
- [ ] **Step 4: 运行确认通过**
  - Run: `pytest tests/test_precision_and_heads.py tests/test_model_and_mask.py -v` → PASS
- [ ] **Step 5: 提交**
  - `git commit -m "fix(model): isolate policy/value/placement heads in fp32 under autocast; feat: precision benchmark"`

---

### Task 3: 精确每轮对齐样本上限 `max_aligned_decisions_per_iter` 与 `SEEDSET_FINAL`

**Files:**
- Modify: `src/autotavern_rl/stats.py`（新增 `SEEDSET_FINAL = 50_000`）
- Modify: `src/autotavern_rl/ppo_train.py:67-136,340-398`
- Modify: `src/autotavern_rl/provenance.py:40-86`（`TRAIN_CFG_ALLOWLIST` 加 `max_aligned_decisions_per_iter`）
- Test: `tests/test_stage2b_budget_and_seeds.py`（新建）

**Interfaces:**
- Produces:
  - `stats.SEEDSET_FINAL = 50_000`（`eval_suite.SEEDSETS` 同步注册 `"final": SEEDSET_FINAL`）。
  - `TrainConfig.max_aligned_decisions_per_iter: int | None = None`：当非 `None` 时，`ppo_update_step` 在 `all_reduce(MIN)` 后把每 rank 的 `aligned_len` 额外限制在 `min(aligned_len, (per_rank_cap // step_chunk) * step_chunk)`（`per_rank_cap = max_aligned_decisions_per_iter // world_size`），随后复用按 `iteration` 播种的 `keep_idx` 均匀随机抽样（Review Focus 5）。

- [ ] **Step 1: 写失败测试**（`tests/test_stage2b_budget_and_seeds.py`）
  - `test_seedset_final_is_disjoint_from_smoke_and_accept`：断言 `seed_for(SEEDSET_SMOKE, 9_999) < SEEDSET_FINAL`。
  - `test_max_aligned_decisions_caps_samples_uniformly`：构造 1,024 条样本的 batch（前半与后半标记不同值），设置 `max_aligned_decisions_per_iter=256, minibatch_size=128, micro_batch_size=64`，断言 `upd["aligned_samples_per_rank"] == 256`、不同 `iteration` 抽样不同、且不偏向前半前缀；同时验证 `max_aligned_decisions_per_iter=None` 保持原有行为。
- [ ] **Step 2: 运行确认失败** → FAIL
- [ ] **Step 3: 实现**
- [ ] **Step 4: 运行确认通过**
  - Run: `pytest tests/test_stage2b_budget_and_seeds.py tests/test_stage2a_train_fixes.py tests/test_stats.py -v` → PASS
- [ ] **Step 5: 提交**
  - `git commit -m "feat(train): add uniform max_aligned_decisions_per_iter cap and SEEDSET_FINAL"`

---

## Milestone B2：Stage 2B 训练核心（Tasks 4–6，合并前必经 Codex 审阅）

### Task 4: `--init-from` 权重初始化加载与 LR 线性 Warmup

**Files:**
- Modify: `src/autotavern_rl/ppo_train.py:67-136,848-873,936-1055,1178-1245`
- Modify: `src/autotavern_rl/provenance.py:40-110`（allowlist 加 `lr_warmup_iters`, `lr_warmup_start`, `init_from_sha256`）
- Test: `tests/test_stage2b_init_and_warmup.py`（新建）

**Interfaces:**
- Produces:
  - `TrainConfig` 字段：`init_from: str | None = None`（解除 `NotImplementedError`，仍保留 `opponent_mix` 待 Task 6、`kl_anchor` 待 Task 5）、`lr_warmup_iters: int = 0`、`lr_warmup_start: float | None = None`。
  - `ppo_train.py` CLI 新增 `--init-from <path>`（覆盖 `train_cfg.init_from`）。
  - `_scheduled_lr(it: int, cfg: TrainConfig) -> float`：`lr_warmup_iters > 0` 且 `1 <= it <= lr_warmup_iters` 时，线性从 `lr_warmup_start`（默认 `0.2 * cfg.lr`）插值到 `cfg.lr`；`it > lr_warmup_iters` 为 `cfg.lr`；每轮 `metrics.jsonl` 写入 `lr`。
  - 加载规则（Review Focus 4）：`resume=True` 且存在已有 checkpoint 时优先恢复断点（不重新覆盖权重）；否则若 `init_from` 非空，加载 `ckpt["model"]` 到 `base_model`（校验 `model_cfg` 兼容，**不加载** `optimizer`、`iteration`、`total_decisions`），记录 `init_from_sha256` 与 `text_emb_report` 到 `run_manifest.json`（不存本地绝对路径，只存文件名与 sha256）。

- [ ] **Step 1: 写失败测试**（`tests/test_stage2b_init_and_warmup.py`）
  - `test_lr_warmup_schedule_endpoints`：`lr=7.5e-5, lr_warmup_iters=10, lr_warmup_start=1.5e-5` → it1=`1.5e-5`，it10=`7.5e-5`，it11=`7.5e-5`。
  - `test_init_from_loads_weights_resets_optimizer_and_records_manifest`：从已训练 1 轮的 tiny checkpoint `--init-from` 启动新 run，断言新 run 第 1 轮初始权重与源 checkpoint 完全一致、`iteration == 1`、AdamW `state` 初始为空、`run_manifest.json` 含 `init_from_sha256` 且不含源路径目录、`metrics.jsonl` 含 `lr`。
  - `test_resume_takes_precedence_over_init_from_when_ckpt_exists`：新 run 跑 1 轮存档后以 `resume=True, init_from=...` 重启，断言从第 2 轮继续而不回退到 `init_from` 权重。
- [ ] **Step 2: 运行确认失败** → FAIL
- [ ] **Step 3: 实现**
- [ ] **Step 4: 运行确认通过** → PASS
- [ ] **Step 5: 提交**
  - `git commit -m "feat(train): add --init-from weight loading and linear LR warmup"`

---

### Task 5: Masked-245 Forward KL Anchor（冻结 `L-600` 参考策略）

**Files:**
- Modify: `src/autotavern_rl/model.py`（新增静态方法 `EntityTransformerPolicy.masked_kl_divergence(ref_logits, cur_logits, mask_bool) -> tuple[Tensor, Tensor, Tensor]`）
- Modify: `src/autotavern_rl/ppo_train.py:67-136,320-720,936-1245`
- Modify: `src/autotavern_rl/provenance.py:40-86`（allowlist 加 `kl_anchor_coef`, `kl_anchor_hold_iters`, `kl_anchor_end_iters` 或结构化白名单）
- Test: `tests/test_stage2b_kl_anchor.py`（新建）

**Interfaces:**
- Produces:
  - `EntityTransformerPolicy.masked_kl_divergence(ref_logits: Tensor, cur_logits: Tensor, mask_bool: Tensor) -> tuple[Tensor, Tensor, Tensor]`：在合法 245 动作上先对 `ref_logits` 与 `cur_logits` 做 masked `F.log_softmax`（FP32，屏蔽非法动作置 0 贡献），返回 `(kl_total, kl_type, kl_target)`（每行标量，满足 `kl_total == kl_type + kl_target` 且均 `>= 0`；Review Focus 1）。
  - `TrainConfig.kl_anchor: dict | None = None`（解除 `NotImplementedError`，允许键：`coef: float = 0.03`, `hold_iters: int = 25`, `end_iters: int = 100`, `ref_ckpt: str | None = None` — 省略 `ref_ckpt` 时默认用 `init_from`）。
  - `_kl_anchor_coef(it: int, kl_anchor: dict | None) -> float`：`it <= hold_iters` 返回 `coef`；`hold_iters < it < end_iters` 线性降到 `0.0`；`it >= end_iters` 返回 `0.0`。
  - `ppo_update_step(..., ref_model: EntityTransformerPolicy | None = None, kl_anchor_beta: float = 0.0)`：当 `ref_model is not None and kl_anchor_beta > 0.0` 时，在每个 microbatch 的同一行过滤 `mb_mask` 上以 `torch.no_grad()` 算 `ref_logits`（`ref_model.eval()`），把 `kl_anchor_beta * kl_total.mean()` 加入 `loss`；跨 rank 汇总并输出 `kl_anchor_beta`, `kl_anchor_total`, `kl_anchor_type`, `kl_anchor_target` 到 `metrics.jsonl`。
  - 启动零更新自检：当 `ref_model` 与初始 `base_model` 来自同一 checkpoint 时，断言首轮首个 microbatch `kl_anchor_total < 1e-6` 且 `first_mb_ratio_max_err < 1e-4`。

- [ ] **Step 1: 写失败测试**（`tests/test_stage2b_kl_anchor.py`）
  - `test_masked_kl_matches_exact_type_plus_target_decomposition`（Review Focus 1）：随机生成 `raw_logits` 与未归一化 `type_logits` 经 `_factor_logits` 构造两套分布，断言 `kl_total` 与 `kl_type + kl_target` 误差 `< 1e-5`、`kl_total >= 0`、两分布相等时 `kl_total == 0`、且对 `type_logits` 加任意常数偏移后 `kl_total` 不变（证明确实做了全局归一化）。
  - `test_kl_anchor_schedule_hold_and_linear_decay`：`coef=0.03, hold_iters=25, end_iters=100` → it1=`0.03`, it25=`0.03`, it62.5≈`0.015`, it100=`0.0`, it150=`0.0`。
  - `test_kl_anchor_pulls_policy_toward_ref_and_logs_metrics`：用不同的 `ref_model` 跑 1 步 `ppo_update_step`，断言 `kl_anchor_total > 0`、`kl_anchor_beta == 0.03`、梯度含 Anchor 贡献且 `first_mb_ratio_max_err < 1e-4`；`beta=0` 时不调用 `ref_model`（不浪费前向算力）。
- [ ] **Step 2: 运行确认失败** → FAIL
- [ ] **Step 3: 实现**
- [ ] **Step 4: 运行确认通过** → PASS
- [ ] **Step 5: 提交**
  - `git commit -m "feat(train): add masked-245 forward KL anchor with type/target decomposition"`

---

### Task 6: PFSP 对手池 `opponent_pool.py` 与多角色席位混合器（`2/4/2/0`）

**Files:**
- Create: `src/autotavern_rl/opponent_pool.py`
- Modify: `src/autotavern_rl/episode_buffer.py`（新增多角色收集路径，保留原有纯 learner 路径向后兼容）
- Modify: `src/autotavern_rl/ppo_train.py`（解除 `opponent_mix` 的 `NotImplementedError`，接入 `OpponentPool`、快照注册、序列化进 checkpoint、新增吞吐遥测）
- Test: `tests/test_opponent_pool.py`（新建）、`tests/test_stage2b_seat_mixer.py`（新建）

**Interfaces:**
- Consumes: `arena.HELD_OUT`, `arena.assert_not_held_out`, `arena.load_policy`, `action_filter.ActionFilter`
- Produces:
  - `class OpponentPool`（`src/autotavern_rl/opponent_pool.py`）：
    - `__init__(self, *, max_active: int = 12, window_tables: int = 256, prior_tables: float = 16.0, prior_win_rate: float = 0.5, pfsp_weight: float = 0.60, uniform_weight: float = 0.25, latest_weight: float = 0.15, max_copies_per_table: int = 2, blocked_sha256: Iterable[str] = ())`
    - `register(self, name: str, ckpt_path: Path, *, step: int, protected: bool = False) -> str`：拒绝 `HELD_OUT` 名称及 `blocked_sha256` 中的同权重文件（Review Focus 3）；超过 `max_active` 时保护锚点（`init`）、最近 3 版、最多 2 个克制者，从最拥挤时段淘汰最老未保护版本。
    - `sample_seats(self, n_seats: int, rng: np.random.Generator) -> list[str]`：按 `60% (1-p)^2 + 25% uniform + 15% latest` 抽样；池内可选版本数足够时单桌同哈希最多 `max_copies_per_table=2` 席。
    - `record_table(self, learner_placements: Sequence[int], opp_placements: Mapping[str, Sequence[int]]) -> None`：对每个版本计算本桌所有 `learner–opp` 配对胜率均值（并列记 0.5，整桌总权重 1），更新最近 `window_tables=256` 桌滑动窗与平滑胜率 $p_j$。
    - `state_dict() / load_state_dict(state)`：支持 checkpoint 断点续训无损恢复。
  - `collect_mixed_episodes(...)`（或扩展 `collect_complete_episodes(..., opponent_mixer=None)`）：
    - `TrainConfig.opponent_mix: dict | None = None`（`{"learners": 2, "snapshots": 4, "bots": 2, "library": 0, "register_every_iters": 50, "max_active": 12, ...}`；2B 中 `library > 0` 仍抛 `NotImplementedError("Stage 2C")`）。
    - 每波按 `wave_idx` 轮换 8 个座位的角色分配（`controlled` 包含 learner 席与 snapshot 席，engine bots 保持非控制席）；snapshot 席按模型哈希合批推理（`torch.no_grad()`, `sample`），使用相同 `ActionFilter`（`record()` 仅在 `env.step()` 后对未被拒动作调用）与三道保险丝；**仅 learner 席轨迹进入 `RolloutBatch`**（Review Focus 3）。
    - `RolloutBatch.stats` 新增 `completed_tables`、`snapshot_infer_s`、`opponent_exposure: dict[str, int]`、`table_outcomes`（供 rank 0 更新 `OpponentPool` 并在 DDP 中 broadcast 池状态同步各 rank；Review Focus 4）。
    - `metrics.jsonl` 新增 `aligned_learner_decisions_per_hour`、`completed_tables_per_hour`、`t_snapshot_infer`、`opponent_exposure`、`pfsp_win_rates`。

- [ ] **Step 1: 写失败测试**
  - `tests/test_opponent_pool.py`：
    - `test_pool_blocks_held_out_by_name_and_sha256`（Review Focus 3）：直接注册 `"L-575"` 抛 `ValueError`；把同字节文件改名为 `"disguised.pt"` 传入 `blocked_sha256` 也抛 `ValueError`。
    - `test_pfsp_weights_tilt_toward_harder_opponents`：版本 A 胜率 0.9、版本 B 胜率 0.1，大量抽样下 B 占比显著高于 A，且 A 仍因 25% 均匀项保持非零曝光。
    - `test_pool_eviction_respects_cap_and_protects_anchor_and_recent`：注册 15 个版本，`len(active) == 12`，`init` 与最近 3 个都在活跃池内。
    - `test_pool_state_dict_round_trip`：保存恢复后胜率与曝光计数完全一致。
  - `tests/test_stage2b_seat_mixer.py`：
    - `test_mixed_rollout_only_puts_learner_steps_in_batch`（Review Focus 3）：`2 learner + 4 snapshot + 2 bot` 跑 1 波，断言 `batch.stats["completed_games"] == 2 * n_games`（而非 `6 * n_games`），`first_mb_ratio_max_err < 1e-4`，且三道保险丝对 snapshot 与 learner 均生效。
    - `test_mixed_rollout_trains_end_to_end_with_init_from_and_kl_anchor`：tiny 模型 2 轮完整 `run_training`（`init_from` + `lr_warmup_iters=2` + `kl_anchor` + `opponent_mix={learners:2, snapshots:4, bots:2}`），断言产出 `metrics.jsonl` 含全部新遥测键、零 NaN、且可 `--resume` 续跑第 3 轮。
    - `test_library_seats_in_stage2b_raise_not_implemented`：`opponent_mix={"learners":2,"snapshots":2,"bots":1,"library":3}` 抛 `NotImplementedError("Stage 2C")`。
- [ ] **Step 2: 运行确认失败** → FAIL
- [ ] **Step 3: 实现 `opponent_pool.py`、扩展 `episode_buffer.py` 与 `ppo_train.py`**
- [ ] **Step 4: 运行确认通过**
  - Run: `pytest tests/test_opponent_pool.py tests/test_stage2b_seat_mixer.py tests/test_episode_buffer.py tests/test_episode_buffer_ddp.py tests/test_stage2a_train_fixes.py -v` → PASS
- [ ] **Step 5: 提交**
  - `git commit -m "feat(stage2b): add PFSP opponent_pool and 2/4/2/0 multi-role seat mixer"`

---

## Milestone B3：Stage 2B 配置、操作手册与 2C 建库前置核查（Tasks 7–8）

### Task 7: Stage 2B 主线 / 对照 / 消融 YAML 配置与 `docs/runbooks/stage2b-node01.md`

**Files:**
- Create: `configs/ppo_stage2b_run1_paper18m.yaml`（`2/4/2/0`, `--init-from` 经 CLI 传、`lr=7.5e-5`, `lr_warmup_iters=10`, `lr_warmup_start=1.5e-5`, `kl_anchor={coef:0.03, hold_iters:25, end_iters:100}`, `max_aligned_decisions_per_iter=65536`, `total_iterations=400`, `slim_every_iters=25`, `eval_every_iters=0` — 全量评估交副卡）
- Create: `configs/ppo_stage2b_ctrl_4v4_paper18m.yaml`（100 iter 4v4 + 同 Anchor/warmup 对照）
- Create: `configs/ppo_stage2b_ctrl_no_anchor_paper18m.yaml`（100 iter `2/4/2/0` + `kl_anchor: null` 对照）
- Create: `configs/ppo_stage2b_ablation_small_base.yaml`、`configs/ppo_stage2b_ablation_small_lam1.yaml`、`configs/ppo_stage2b_ablation_small_type_ent.yaml`（200 iter, `max_aligned_decisions_per_iter=32768`, 统一小模型基准对比 `gae_lambda=1.0` 与 `entropy_mode=type_only`）
- Create: `docs/runbooks/stage2b-node01.md`（使用 `docs/HANDOFF.md` §4 的 node01 模板，覆盖 B1 零成本诊断与 18M 精度四格、B2 20 轮 smoke、B3 Run 1 主线 + 副卡消融与 watch 评估启动命令）
- Test: `tests/test_stage2b_configs.py`（新建：加载全部新 YAML，校验 `TrainConfig.from_yaml` 无未知键、`check_reserved()` 通过、关键超参严格对齐 spec §5.5 `v2`）

- [ ] **Step 1: 写失败测试** → **Step 2** 确认 FAIL → **Step 3** 编写全部 YAML 与手册 → **Step 4** 确认 PASS → **Step 5** 提交 `feat(configs): add Stage 2B Run 1, control, ablation configs and node01 runbook`

---

### Task 8: 2C 建库前置只读核查脚本 `scripts/audit_library.py`

**Files:**
- Create: `scripts/audit_library.py`
- Test: `tests/test_audit_library.py`（新建）

**Interfaces:**
- Consumes: `opponent_library.load_library`, `opponent_library.LibrarySeatController`, `taverngym.BatchEnv`
- Produces:
  - `python scripts/audit_library.py --library <jsonl.gz> --curves <json> --out <json> [--sample-draws 1000]`：
    1. **隐藏 counter 往返审计**：检查 `BatchEnv.save()` 玩家对象里的全部顶层键（除 `board/hand/tier` 外的隐藏状态字段，如 aura/gem/spell counters），报告哪些字段当前未由 `opponent_library` 复制、注入后是否归零或残留原局状态；
    2. **来源桌隔离审计**：若同时传 `--train-library` 与 `--exam-library`，断言两者 `source_seed` 交集为空；
    3. **阵容多样性审计**：模拟 `LibrarySeatController._pick` 在 T1～T4 × 第 1～15 回合抽样，报告每档每回合唯一来源桌数、唯一条目数与有效唯一条目数 $N_{\mathrm{eff}} = 1/\sum p_i^2$（识别 8 近邻抽样导致的重复曝光）。
  - 本脚本只读，不修改已冻结的 `R1-v0` 库。

- [ ] **Step 1: 写失败测试**（小库夹具，断言 `audit_library.main` 输出 JSON 含 `hidden_player_fields`、`split_overlap_seeds == 0`、`effective_unique_entries`）→ **Step 2** FAIL → **Step 3** 实现 → **Step 4** PASS → **Step 5** 提交 `feat(library): add read-only hidden-counter and diversity audit script for 2C prep`

---

## 收尾与 2C 交接

- 每个里程碑合并后按手册在 node01 验证；
- Run 1 跑到 it400（并视趋势续跑到 it800～it1600）期间，副卡按 spec §5.5 `v2` 顺序完成：18M 精度 → small `λ=1.0` → small `type_only` → 18M 对照 → 视需要跟进特权 Critic 与 BGE 文本；
- 待 `audit_library.py` 报告出隐藏 counter 缺口并修复为 `R1-v1` / 2C 训练库、且 2B 达到 §5.5 `v2` 的四条 2B→2C 晋级门槛后，再单独编写 Stage 2C 实现计划。
