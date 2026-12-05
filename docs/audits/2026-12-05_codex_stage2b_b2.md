# Codex Red-Team Audit — Stage 2B Milestone B2 (2026-12-05)

- **Model**: OpenAI Codex CLI (gpt-6.2-astra, easoning_effort=high, ead-only)
- **Scope**: Stage 2B Tasks 4–6 (--init-from + LR warmup, masked-245 forward KL anchor, PFSP OpponentPool + 2/4/2/0 seat mixer), scripts/diagnose_r2.py fix, and B1 results archive.
- **Cap**: Max 2 rounds per AGENTS.md §4 (P0/P1 fixed, P2 logged to docs/backlog.md).

---

## Round 1 (Full Diff Review — commit 3115ecc)

**B2 需要先修复再合并。** 根据所给 diff，有 4 项 P0 和 2 项 P1。最直接的故障是，rank 0 在启动时遇到磁盘配额错误，另一张卡会等待一个 rank 0 已经无法参加的 collective。另一个独立问题是，正常的对手池淘汰可以删掉最近一次完整 checkpoint 恢复时仍需要的文件。

### P0 · 阻止合并

1. **启动时写入或注册初始快照失败，会让两个 rank 走入不同控制流。** `src/autotavern_rl/ppo_train.py:1407–1423` 中，只有 rank 0 调用 `_save_pool_snapshot_atomic()`，随后其他 rank 进入 `dist.barrier()`。若磁盘检查抛出 `DiskGuardError`，rank 0 到不了 barrier。紧接着的 `register()` 也有同样问题，文件缺失或 HELD_OUT 校验失败会让另一 rank 等在 `broadcast_object_list()`。建议把写入和注册放进同一个 rank-0 操作，向所有 rank 广播成功状态或错误，再统一继续或退出。周期性注册处也要覆盖 `DiskGuardError` 以外的文件操作错误。见 `src/autotavern_rl/ppo_train.py:1887–1908`。

2. **启动 KL 校验按 rank 单独抛错，而且校验发生时参数已经更新。** 首个 KL 值取自各 rank 自己的第一批数据，`src/autotavern_rl/ppo_train.py:603–607` 将其保存为本地标量，`src/autotavern_rl/ppo_train.py:774–779` 将其单独返回。调用方等 `ppo_update_step()` 返回，并要求 `opt_steps > 0`，才按本地阈值抛错。若只有一个 rank 测得 `KL >= 1e-6`，另一个会继续进入后续 collective。三个常规 KL 指标加入平均列表，不能同步这个单独的判定。应在第一次 `optimizer.step()` **之前**，由所有 rank 对校验失败标志做 `all_reduce(MAX)`，统一退出。见 `src/autotavern_rl/ppo_train.py:1643–1662`。

3. **淘汰快照会破坏仍在保留的完整 checkpoint。** 完整 checkpoint 保存对手池状态，池条目中只有 `ckpt_path` 和 SHA，没有快照权重。新版本注册后，代码立即 `unlink()` 被淘汰的文件，随后才判断本轮是否保存完整 checkpoint。只要一次淘汰发生在两次完整保存之间，此时中断，再恢复最近的完整 checkpoint，就可能在抽到旧对手时发现文件已被删除。即使本轮新 checkpoint 保存成功，更早的保留版本仍可能依赖该文件。应在完整 checkpoint 成功落盘后，按**所有保留 checkpoint 和当前池**的引用回收快照。见 `src/autotavern_rl/ppo_train.py:1507–1513`、`src/autotavern_rl/ppo_train.py:1897–1913`、`src/autotavern_rl/opponent_pool.py:289–312`。

4. **HELD_OUT 的 SHA 隔离在默认配置和恢复路径都能失效。** 新运行默认使用空的 `blocked_sha256`。把 HELD_OUT 文件原样改名后，文件名检查和空 SHA 集合均会放行。恢复时，`load_state_dict()` 又用旧 checkpoint 的屏蔽集合覆盖当前配置，并直接重建条目。首次加载对手时，`get_model()` 按路径读取文件，用保存的 SHA 当缓存键，没有核对实际文件内容。因此，即使启动时提供了正确的屏蔽集合，恢复也可能使用后来被替换的 HELD_OUT 文件。应提供权威的 HELD_OUT 摘要集合，恢复时保留当前禁用项，并在首次加载文件时核对实际摘要、条目摘要及禁用集合。见 `src/autotavern_rl/ppo_train.py:1082–1101`、`src/autotavern_rl/opponent_pool.py:126–139`、`src/autotavern_rl/opponent_pool.py:313–339`、`src/autotavern_rl/opponent_pool.py:386–395`。

### P1 · 阻止合并

5. **受保护的初始对手仍依赖外部 `--init-from` 文件。** 使用 `--init-from` 时，训练直接把源 checkpoint 的路径注册成 `init`。用户归档源运行、源运行清理旧 checkpoint，或将 B2 运行目录搬到另一台机器后，B2 即使保留了自己的完整 checkpoint 和 `checkpoints/pool/`，也可能无法恢复初始对手。建议在首次注册时把经过 HELD_OUT 校验的初始对手保存为池内的策略快照，池内条目使用相对路径。见 `src/autotavern_rl/ppo_train.py:1401–1423`、`src/autotavern_rl/opponent_pool.py:295–306`。

6. **恢复时可以静默切换 KL 参考策略，也可能在 KL 已结束后因旧文件缺失而启动失败。** 学习者权重正确地优先从 `--resume` 恢复，但参考模型每次启动都从本次配置的 `ref_ckpt` 或 `init_from` 重新读取，没有核对原运行的参考 SHA。恢复时传入另一个 `--init-from`，便可能在 warmup 后半程继续使用原优化器，却对一个新策略施加 KL 惩罚。反过来，若已过 `end_iters`，余下所有更新的 `beta` 都是零，启动仍要求参考文件存在。建议随完整 checkpoint 保存参考身份，在仍需 KL 时按摘要恢复，在剩余系数全零时跳过参考模型加载。见 `src/autotavern_rl/ppo_train.py:1331–1366`、`src/autotavern_rl/ppo_train.py:1507–1513`、`src/autotavern_rl/ppo_train.py:1629–1633`。

### P2 · 非阻塞

- **KL 分解满足数学恒等式，当前实现只保证数值近似。** `kl_total` 独立求和，`kl_type` 和 `kl_target` 各自求和，三个结果又分别截断到非负。FP32 舍入足以使返回值不满足逐位相等。测试也只检查 `allclose`。若接口确实要求精确的 `kl_type + kl_target == kl_total`，可从最终两个分量计算返回的总量，并保留直接 245 项 KL 作为独立数值对照。见 `src/autotavern_rl/model.py:412–418`、`src/autotavern_rl/model.py:438–448`、`tests/test_stage2b_kl_anchor.py:47–54`。
- **两项验收测试可能漏报回归。** 混合座位测试中的两个对手都从学习者的同一份权重生成，误把对手决策写入 batch 时，首次 PPO ratio 仍可能接近 1。建议用刻意不同的对手策略或可追踪的座位标记验证 batch 来源。R2 的 parity 断言则处于 `if` 内，一旦样本不满足条件，测试会跳过核心断言；使用明确满足条件的固定样本即可。见 `tests/test_stage2b_seat_mixer.py:27–34`、`tests/test_stage2b_seat_mixer.py:54–65`、`tests/test_diagnose_r2.py:61–66`。

**其余重点。** 所给改动中，`--init-from` 只向学习者加载模型状态，零文本表转非零时会保留目标文本表并清零 `text_proj.weight`。LR 按当前迭代号计算，同配置恢复会沿原 warmup 继续。新增 manifest 字段传入文件名和 SHA，新增 metrics 字段中未见直接写入本地路径。KL 先在 FP32 下对完整动作轴归一化，空动作组使用有限占位值，`beta == 0` 会跳过更新中的参考前向。混合 rollout 只从 `learner_active` 构造 `step_meta`，两种座位的 `ActionFilter.record()` 均在 `env.step()` 返回后按接受标志执行。三个 fuse 的改动均覆盖快照座位。PFSP 对同桌同版本只追加一个平均胜率，平局计 0.5。R2 的两条评分路径都构造了包含 `id`、`response`、`error` 的记录再调用 `score_answer()`。以上是静态审查结果，未执行命令或测试。

VERDICT: FIX-FIRST

---

## Round 2 (Fix Verification — commit a9b4da)

**阻止合并的还有两项。** 原第 1 项 P0 修好了启动路径，但周期性注册仍有仅 rank 0 退出的路径。原第 6 项 P1 修好了带参考 SHA 的 checkpoint，但旧 checkpoint 在 KL 仍生效时仍能静默更换参考策略。

| 轮一编号 | 最终核验 |
|---|---|
| **1 · P0，部分修复** | 启动时，rank 0 将初始快照校验、写入、注册的结果放进同一次广播，各 rank 收到结果后统一继续或抛错。周期性注册却只捕获 `DiskGuardError` 和 `OSError`。`register()` 会调用 `assert_allowed_file()`，摘要命中禁用集合时明确抛出 `ValueError`。该异常能跳出 rank 0 的注册分支，其他 rank 仍可能等在后续 collective。应把周期性注册的成败也纳入各 rank 共同处理的状态。见 `src/autotavern_rl/ppo_train.py:1525–1559`、`src/autotavern_rl/ppo_train.py:2015–2039`、`src/autotavern_rl/opponent_pool.py:92–106`、`src/autotavern_rl/opponent_pool.py:150–156`。 |
| **2 · P0，已修复** | 首次 `optimizer.step()` 前，各 rank 对首批 KL 执行 `all_reduce(MAX)`，再用同一个值判断 `>= 1e-6`。任一 rank 超限，所有 rank 都在更新权重前退出。见 `src/autotavern_rl/ppo_train.py:707–731`、`src/autotavern_rl/ppo_train.py:1784–1788`。 |
| **3 · P0，已修复** | 周期性淘汰只移除池条目。完整 checkpoint 保存后才回收文件，保留范围覆盖当前池和所有保留 checkpoint 的引用。任一保留 checkpoint 缺少引用清单时，本次回收直接返回。见 `src/autotavern_rl/ppo_train.py:1180–1216`、`src/autotavern_rl/ppo_train.py:1644–1654`、`src/autotavern_rl/ppo_train.py:2027–2035`。 |
| **4 · P0，已修复** | 默认池纳入三个 HELD_OUT 摘要。恢复时合并内置、当前配置和 checkpoint 的禁用集合，并检查恢复条目。首次加载模型时重新计算文件摘要，检查禁用集合及条目摘要，通过后才加载权重。见 `src/autotavern_rl/arena.py:37–45`、`src/autotavern_rl/opponent_pool.py:78–106`、`src/autotavern_rl/opponent_pool.py:337–365`、`src/autotavern_rl/opponent_pool.py:424–440`。三个摘要与原始文件的对应关系仅有 diff 注释说明。 |
| **5 · P1，已修复** | 新运行先校验外部 `init_from`，再把初始策略写入本次运行的 `checkpoints/pool/snap_init.pt`。池条目只保存 `snap_init.pt`，恢复时按当前 `pool_dir` 解析，初始对手不再依赖源文件。见 `src/autotavern_rl/ppo_train.py:1525–1547`、`src/autotavern_rl/ppo_train.py:1565–1568`、`src/autotavern_rl/opponent_pool.py:408–415`。 |
| **6 · P1，部分修复** | 新完整 checkpoint 会保存参考 SHA，剩余 KL 系数全零时也会跳过参考模型加载。但旧 checkpoint 缺少该字段时，`resumed_kl_ref_sha256` 保持 `None`。若 KL 仍生效，摘要不匹配检查会被跳过，本次 `init_from` 或 `ref_ckpt` 的 SHA 随即成为新的参考身份。应在这种恢复条件下核实原运行记录的摘要，无法核实时明确报错。见 `src/autotavern_rl/ppo_train.py:1397–1401`、`src/autotavern_rl/ppo_train.py:1413–1419`、`src/autotavern_rl/ppo_train.py:1448–1465`、`src/autotavern_rl/ppo_train.py:1644–1651`。 |

**另有一处新增 P0，完整 checkpoint 保存后的文件操作也可能让 DDP 失步。** rank 0 保存完整 checkpoint 后，还要写引用清单并执行回收。若磁盘恰在此时写满，`tmp.write_text()` 或 `os.replace()` 抛出的 `OSError` 会被重新抛出。回收时的 `unlink()` 也可直接抛出 `OSError`。调用处所示的处理只捕获 `DiskGuardError`，这两条新增路径都绕过它，其他 rank 可能继续等待后续同步。应将这些操作的失败一并传入所有 rank 共用的保存结果。见 `src/autotavern_rl/ppo_train.py:1166–1177`、`src/autotavern_rl/ppo_train.py:1190–1196`、`src/autotavern_rl/ppo_train.py:1213–1216`、`src/autotavern_rl/ppo_train.py:1652–1656`。

以上为所给 stdin diff 的静态核验，未运行测试。

VERDICT: FIX-FIRST

---

## Post-Round-2 Final Surgical Fixes (No Round 3 per AGENTS.md §4)

1. **Periodic pool registration exception propagation**: ppo_train.py catches non-IO exceptions (e.g., ValueError) during periodic rank-0 opponent_pool.register(...) and broadcasts the error through the existing dist.broadcast_object_list so all DDP ranks raise in lockstep instead of deadlocking.
2. **Checkpoint save/sidecar/GC OSError guard**: _safe_save_rank0 catches (DiskGuardError, OSError) around save_full, _write_pool_refs_sidecar, and _gc_unreferenced_pool_snapshots so rank-0 disk/IO failures never desync DDP ranks.
3. **Legacy checkpoint KL ref fail-closed on active --resume**: when resuming with active KL (
eeds_kl_ref=True) from a checkpoint lacking kl_anchor_ref_sha256, un_training falls back to un_manifest.json (extra.kl_anchor_ref_sha256) and raises ValueError if still unverifiable (never silently binds a new reference policy). Verified by new unit test in 	ests/test_stage2b_kl_anchor.py.
