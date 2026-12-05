# Codex Read-Only Red-Team Audit — Stage 2A Milestone M4

- **Date**: 2026-12-05
- **Scope**: Task 7 (`firestone_curves.py`), Task 8 (`opponent_library.py`), Task 9 (`eval_r1.py`), Task 10 (`arena.py`, `pyproject.toml` openskill), Task 11 (`eval_suite.py`, resume hooks in `eval_bench.py`, `artifact_sync.upload_file(remote_name=)`, provenance allowlist) + tests
- **Auditor**: OpenAI Codex CLI (`codex exec -s read-only --ephemeral -`, model `gpt-6.2-astra`, reasoning effort `high`), diff via stdin
- **Author**: Claude Code
- **Rounds**: 2 (cap per `AGENTS.md` §4). Round 1 on `3841da2` (`git diff origin/main...HEAD`), prompt also asked to list "defensive code beyond the plan" separately. Round 2 only checked the Round-1 fixes (`git diff 3841da2..f5c5736`), "no new findings except P0".

## Resolution summary

R1 verdict **FIX-FIRST** (2 P0, 11 P1, 4 P2). R2 verdict **FIX-FIRST**: 8 FIXED, #4 dispute accepted (`ACCEPT-DISPUTE`), 5 NOT FIXED, 1 NEW-P0. The 5 NOT FIXED items and the NEW-P0 share one cause (inputs digested once when a long-running watcher starts) and were fixed after R2 in the follow-up commit without a third Codex round. Every fix has a test that fails before the fix and passes after it. The 4 P2s and the disputed #4 are in `docs/backlog.md`.

| R1 # | Sev | Finding (short) | R1 fix (`f5c5736`) | R2 | After R2 |
|---|---|---|---|---|---|
| 1 | P0 | Library opponents depend on which other seats are alive (pairing breaks) | independent RNG per (game seed, turn, seat) | FIXED | — |
| 2 | P0 | R2 resume not bound to the question set | `bench_sha256` (labels + states) in the resume config | NOT FIXED (digest taken at watcher start) | inputs re-snapshotted per checkpoint; re-checked after R2 |
| 3 | P1 | Stall fuse never fires with float `F_TURN` keys | turn key stored as given | FIXED | — |
| 4 | P1 | Sampled decoding RNG seeded per chunk | disputed: reproducible for a fixed chunk size (part of resume config); policy sampling is never shared across models; pairing = seed/seat/opponents | ACCEPT-DISPUTE | backlog P2 |
| 5 | P1 | Torn progress tail, new records appended after it | `_load_progress` truncates the tail; committed files read strictly | NOT FIXED (bad middle line truncated later records) | only an unterminated tail is cut; bad complete lines are skipped |
| 6 | P1 | Recovery data deleted before summary commits | cleanup after the summary write | FIXED | — |
| 7 | P1 | Watch skips "complete" without config check | stored config (incl. ckpt sha) compared before skipping | NOT FIXED (sha cache by size+mtime) | cache key adds inode + ctime |
| 8 | P1 | Curves/library digest vs used bytes | curves parsed from hashed bytes; library hash re-checked before chunks | NOT FIXED (swap during the last chunk) | inputs re-checked after every chunk; a chunk played on replaced inputs is not committed |
| 9 | P1 | R3 name collisions silently skip/overwrite | refuse same name with different bytes | FIXED | — |
| 10 | P1 | `--name` path traversal | `^[A-Za-z0-9_.-]{1,96}$`, not `.`/`..` | FIXED | — |
| 11 | P1 | `compare_r1` compares different exams | rows carry tier + decoding; mismatch refused | NOT FIXED (library/curves, legacy rows) | rows carry `condition` (library/curves digests); rows without metadata refused |
| 12 | P1 | Partial collection published as a full library | `collect_entries` raises at `max_steps` | FIXED | — |
| 13 | P1 | Failed restore after refused injection swallowed | raises `RuntimeError` | FIXED | — |
| R2 NEW-P0 | P0 | Watch records start-up R3 pool digests, loads current weights | — | — | same per-checkpoint snapshot + pre-chunk check |
| 14-17 | P2 | injection mark before Recruit confirmed; missing `next_eid`; EndTurn diag double count on rejection; `--period` label | — | — | backlog |

Defensive code beyond the plan (Codex R1 list): keep `load_policy` model_cfg check, post-injection legal-action check, duplicate-`k` merge check, archive digest; Codex suggested removing the `_after_subtask` test hook — kept (a no-op seam, cheaper than patching the atomic writer in every resume test).

---

## Round 1 — raw output

codex
1. [P0] `src/autotavern_rl/opponent_library.py:228` — R1 的对手抽样依赖哪些座位还活着。死亡座位跳过抽样，后续座位共用同一个 RNG。如果模型 A 的对局中座位 2 已淘汰，而模型 B 的对局中它仍存活，那么同一 `k`、同一回合、同样存活的座位 3 会取到不同的噪声和候选棋盘。`compare_r1` 的 seed/seat 检查仍会通过。建议按 `(game_seed, turn, seat)` 派生独立 RNG，并用两种不同的存活座位集合验证共同座位拿到相同棋盘。

2. [P0] `src/autotavern_rl/eval_suite.py:125`、`src/autotavern_rl/eval_bench.py:506` — R2 的续跑配置没有绑定题库内容，恢复时却直接信任旧记录的 `response`、`correct` 和 `graded`。更换 `--bench-root`，或原地更新同 ID 的题面、状态或标签后，旧题成绩和新题成绩可以进入同一报告。建议把题目、状态和标签的内容摘要写入配置，在读取进度前校验。新答题分支仍调用原来的答题函数和 scorer，问题出在跨输入复用成绩。

3. [P1] `src/autotavern_rl/opponent_library.py:277`、`src/autotavern_rl/eval_r1.py:172` — stall fuse 接收浮点 `F_TURN`，保存时却转成 `int`。只要输入是非整数，例如连续传入 `0.25`，每次都会与保存的 `0` 不等，第 201 次仍不会触发。现有测试只传整数，diff 也没有给出 `F_TURN` 必为整数的契约。建议原样保存比较用的 turn key，或统一传入模拟器的整数回合。

4. [P1] `src/autotavern_rl/eval_r1.py:307`、`src/autotavern_rl/arena.py:130` — `sample` 模式只用 chunk 的第一个 seed 初始化一次 Torch RNG。改变 chunk 大小、T0 分组或同批其他对局的结束时间，都会改变固定 `k` 获得的策略抽样。模拟器 seed 和座位仍然相同，但单独重跑该局不能复现原来的动作轨迹。建议 R1 按游戏、R3 按桌和座位维护采样流，并验证同一 checkpoint 在不同 chunk 大小下的逐局结果。

5. [P1] `src/autotavern_rl/eval_suite.py:84`、`src/autotavern_rl/eval_suite.py:196` — R2 读取进度时跳过损坏的尾行，随后直接以追加模式打开原文件。新记录会接在残缺 JSON 后面。再中断一次，下次恢复仍会在同一处停止，已完成的后续题目全部重答。建议追加前把文件截到最后一条完整记录的字节边界，并只对进度文件容忍残缺尾行。已原子提交的 chunk 遇到坏行应报错，否则可能用部分数据生成完整报告。

6. [P1] `src/autotavern_rl/eval_suite.py:178`、`src/autotavern_rl/eval_suite.py:216`、`src/autotavern_rl/eval_suite.py:287` — R1、R2、R3 都在 `summary.json` 提交完成标记之前删除恢复数据。进程若在删除后、`eval_suite.py:346` 写入前退出，最终结果已经落盘，重启却会重新执行整个子任务。建议先原子提交 summary，再清理对应的 `.parts`。这个窗口会重跑整个已完成子任务，超出了计划允许丢弃的进行中 chunk。

7. [P1] `src/autotavern_rl/eval_suite.py:370` — watch 只看 `status == "complete"` 就跳过 checkpoint，绕过 `run_one` 的配置检查。训练回退后用同一步号写出不同权重，或用同一前缀更改评测配置，watch 都会保留旧成绩且不提示。建议跳过前核对当前 checkpoint SHA 和评测配置，复用一次性运行的校验逻辑。

8. [P1] `src/autotavern_rl/eval_suite.py:113`、`src/autotavern_rl/eval_suite.py:133` — watch 启动时只加载一次曲线，却为每个 checkpoint 重新计算磁盘文件的 SHA。运行期间替换曲线后，新报告会登记新 SHA、实际使用旧曲线。此时中断并重启，同一评测的剩余 chunk 就会使用新曲线，而配置检查仍通过。建议从同一份输入字节解析曲线并计算摘要，让两者在整个子任务内保持一致。

9. [P1] `src/autotavern_rl/eval_suite.py:228`、`src/autotavern_rl/eval_suite.py:231` — R3 用文件 stem 和候选的 `--name` 标识模型，冲突时会静默跳过或覆盖权重。例如候选叫 `L-575`、池里也有真正的 `L-575.pt`，参考模型会被跳过，报告无法给出对它的比较。来自不同目录的两个 `slim_step_00000025.pt` 也只会留下一个。建议在开桌前拒绝同名异 SHA 的输入，对确实相同的 checkpoint 显式去重。

10. [P1] `src/autotavern_rl/eval_suite.py:292`、`src/autotavern_rl/eval_suite.py:357` — `--name` 同时用作路径和公开报告标签。传入绝对路径会绕开 `--out`，该路径还会进入 summary；传入 `../已有目录` 可以让最终清理删除预期输出根之外的 `.parts`。建议在创建目录前要求 `--name` 和 watch 前缀是单个安全文件名，并在递归清理前确认目标位于本次评测目录内。

11. [P1] `src/autotavern_rl/eval_r1.py:340`、`src/autotavern_rl/eval_r1.py:448` — R1 的逐局记录缺少 tier 和 decoding，配对比较只校验 seed 和 seat。把 `T0/sample` 与 `T4/greedy` 的游戏文件传给 `compare_r1`，它会正常返回一个没有注明两边评测条件的 CI。建议给逐局文件绑定评测元数据，包括 tier、decoding 和对手库/曲线标识。用于比较 checkpoint 时校验条件一致，并在比较结果中写明 decoding。

12. [P1] `src/autotavern_rl/opponent_library.py:122` — 收集循环耗尽 `max_steps` 后直接返回部分条目，调用方仍会保存标有请求 `max_turn` 的库。若收集卡在早期回合，后续评测会为缺失回合反复选取较早的棋盘，只放大数值，棋盘构成和酒馆等级仍来自早期。建议区分正常结束和步数耗尽，耗尽时报告未完成的游戏与最后回合，阻止这次收集被发布为完整库。

13. [P1] `src/autotavern_rl/opponent_library.py:253` — 注入失败后，恢复原始状态的 `env.load` 如果也失败，异常会被吞掉，调用方继续使用注入前的 observation。此时无法确认模拟器状态是否已经恢复，仍有可能把该局计入正式成绩。建议恢复失败时终止或截断该局，并单独记录原因。现有拒绝测试中的替身从未修改环境，覆盖不到“状态已改变且恢复失败”的情况。

14. [P2] `src/autotavern_rl/eval_r1.py:123` — `_inject` 在确认保存状态处于 `Recruit` 之前就把 `F_TURN` 标为已处理。如果某个相位与随后开始的招募阶段共享同一特征值，该回合会漏掉注入。diff 没有给出足以排除这种相位顺序的模拟器契约。建议用保存状态的招募回合确认处理标记，或补一个覆盖该相位切换的测试。成功注入后的重新观察，以及撤销注入后的再次观察，顺序是正确的。

15. [P2] `src/autotavern_rl/opponent_library.py:225`、`src/autotavern_rl/opponent_library.py:243` — 缺少 `next_eid` 时从 0 分配实体 ID，结束时又不会写回计数器。如果加载到这种状态，注入实体可能与现有实体重号。diff 没有证明 37.0.2 的正常存档会缺这个字段。建议把它作为注入所需字段，缺失时拒绝本次注入。

16. [P2] `src/autotavern_rl/eval_r1.py:213` — `EndTurn` 的诊断和动作计数在 `env.step` 前就提交。若该动作被拒绝、下一步重试，同一招募回合会被统计两次。建议保留 step 前的棋盘快照，在确认动作成功后才累计诊断和重置计数。两个新评测循环中的 `ActionFilter.record()` 本身都已放在 step 后，并排除了被拒绝的动作。

17. [P2] `src/autotavern_rl/firestone_curves.py:92`、`src/autotavern_rl/firestone_curves.py:114` — CLI 允许改变 `--period`，输出却始终标记 `curve_source="37.2"`。只要另一个 period 也有四个可读文件，就会生成来源标错的曲线。建议 M4 仅接受计划指定的 `last-patch`，或从已验证的归档元数据确定 patch。

## Defensive code beyond the plan

- **保留** `src/autotavern_rl/arena.py:52` 的 checkpoint `model_cfg` 检查。混合架构评测中，明确指出哪个 checkpoint 缺少架构信息，比使用默认架构后在加载权重时失败更容易定位。
- **保留** `src/autotavern_rl/eval_r1.py:138` 的注入后合法动作检查。它能发现模拟器接受了存档、但 ready 座位无法行动的情况。恢复原状态失败时应按第 13 项处理。
- **保留** `src/autotavern_rl/eval_r1.py:429` 的重复 `k` 检查。代价很小，能阻止重复 chunk 改变统计权重。合并时也应核对预期 `k` 是否齐全。
- **保留** `src/autotavern_rl/firestone_curves.py:80` 的归档内容摘要。它让曲线来源可核对，无需在报告中保存本地路径或原始归档。
- **建议移除** `src/autotavern_rl/eval_suite.py:44` 的生产空函数 `_after_subtask`。测试可以在已有的原子 summary 写入点触发中断，也更贴近实际需要覆盖的提交边界。

VERDICT: FIX-FIRST

---

## Round 2 — raw output

#1 FIXED  
#2 NOT FIXED — `bench_sha` 只在 watch 启动时计算。运行中原地更新题库后，后续 checkpoint 会用新题库评分，summary 仍记录旧摘要。（src/autotavern_rl/eval_suite.py:155）  
#3 FIXED  
#4 ACCEPT-DISPUTE  
#5 NOT FIXED — `_load_progress` 遇到文件中间的坏行也会截断。旧版追加故障可能已在坏行后写入完整答题记录，恢复时这些记录会被一起删除。（src/autotavern_rl/eval_suite.py:120）  
#6 FIXED  
#7 NOT FIXED — 同一步号换成等长权重并保留 `mtime_ns` 时，watch 会命中旧 SHA 缓存，继续跳过已经换过权重的 checkpoint。（src/autotavern_rl/eval_suite.py:65）  
#8 NOT FIXED — 曲线已从同一份字节解析并计算摘要。对手库仍在校验后按路径重新打开，新增测试就在这两步之间换库。若这是最后一个 chunk，结果会带着旧摘要提交。（src/autotavern_rl/eval_suite.py:220）  
#9 FIXED  
#10 FIXED  
#11 NOT FIXED — `compare_r1` 只核对 tier 和 decoding，同一 tier 使用不同对手库或曲线仍能生成配对 CI。两份都缺少 tier 和 decoding 的旧文件也会通过检查。（src/autotavern_rl/eval_r1.py:457）  
#12 FIXED  
#13 FIXED  
NEW-P0 src/autotavern_rl/eval_suite.py:192 — 修复前每个 checkpoint 都重新计算 R3 对手池摘要。现在 watch 始终登记启动时的摘要，R3 却按路径加载当前权重。替换池文件后，后续候选对新对手打出的成绩会被记到旧对手名下。

VERDICT: FIX-FIRST

---

## Follow-up: bot-relative R1 ladder (one round, after the architecture review)

Change (Koro 2026-12-05, via the architecture review): Firestone 37.2 curves do not separate tiers (season reset + survivorship), so R1-v0 tiers become a bot-relative ladder (base = per-turn median bot `board_stats` over train + exam; T1..T4 = base × 1.0/1.5/2.25/3.375; `curve_source=sim_bot_relative`). One Codex round on the change only (`git diff 3afbb34..56a336f` plus the spec edit), as agreed for a small change.

Verdict **FIX-FIRST** (3 P1, 2 P2). All three P1s and the two simple P2s were fixed with tests that fail before the fix; no second round.

| # | Sev | Finding | Fix |
|---|---|---|---|
| 1 | P1 | `--curves-only` stamps the installed simulator version (and default `max_turn`) on an old library | reads both libraries' `sim_version`/`max_turn`, refuses a mismatch, uses them |
| 2 | P1 | median silently drops empty boards | zeros count toward the median; only a non-positive median is treated as missing for the log fill |
| 3 | P1 | chunks saved before the change would `KeyError` on merge | merge refuses them with a clear "older eval_r1" error (no silent zero) |
| 4 | P2 | merge keeps only the first chunk's `curve_source` | mixed `curve_source` across chunks is refused |
| 5 | P2 | `frac_in_0.5_2` shows 0.0 with no samples; weak test | `None` when there are no samples; stronger arithmetic test in backlog |

### Raw output

**P1 · `--curves-only` 可能把旧库标成当前模拟器版本。** `src/autotavern_rl/opponent_library.py:400` 只取两个库的条目，丢弃库头元数据。`src/autotavern_rl/opponent_library.py:334` 随后用当前安装的 `taverngym.game_version()` 填写 `sim_version`。升级模拟器后重算旧库，会得到由旧版本阵容算出、却标为新版本的曲线。这个入口应读取并核对两个库记录的版本。它也会把 CLI 默认的 `max_turn=15` 用于旧库，按非默认回合数采集的库需要显式重传该参数才能复现原曲线。见 `src/autotavern_rl/opponent_library.py:388`、`src/autotavern_rl/opponent_library.py:401`。

**P1 · 中位数静默排除了零战力条目。** `src/autotavern_rl/opponent_library.py:326` 在计算中位数前过滤 `board_stats <= 0`。例如某回合有 `[0, 10, 20]` 三个条目，规定的基准是 `10`，实现给出 `15`，四档目标都会偏高。如果库格式保证战力严格为正，可以在读取时显式拒绝违规条目。否则应计入零值，并明确零中位数如何参与对数插值。当前 diff 没有给出库格式的这项保证。

**P1 · 旧分块不能直接续跑合并。** `src/autotavern_rl/eval_r1.py:441` 新增两个必读计数，`src/autotavern_rl/eval_r1.py:448` 直接从每块的 `timing` 取值。改动前保存的块没有这些键，合并时会触发 `KeyError`，T0 也受影响。续跑入口若允许复用旧块，应识别并重跑受影响的块，不能将未知的历史计数补为零。

**P2 · 合并只认第一块的曲线来源。** `src/autotavern_rl/eval_r1.py:449` 对同源分块能保留 `curve_source`，但传入不同来源的块时，报告只采用第一块的标签。正常套件调用已把曲线文件哈希放入 `condition`，因此这主要影响直接调用 `merge_r1` 的场景。见 `src/autotavern_rl/eval_suite.py:247`。

**P2 · 缩放统计的测试没有验证关键算术。** `src/autotavern_rl/eval_r1.py:422` 在分母为零时报告 `0.0`，T0 或全部注入失败时，会把“没有样本”显示成“命中率 0%”。`tests/test_eval_r1.py:66` 只断言比例在 `[0, 1]` 内，漏减一次回滚或合并时错用未加权平均都可能通过。建议用两块不同分母、含一次回滚的已知计数断言最终分子和分母。

**其余核对。** 对严格为正的条目，代码先按回合取中位数，再调用 `_fill_log_linear`，最后乘四档倍率，因此默认倍率保证同一回合 `T1 < T2 < T3 < T4`。插值函数正文未出现在 diff 中，无法独立核实缺失回合的具体数值。两个 CLI 路径都使用 train 和 exam，输出保留 `curves` 并记录两个库文件的 SHA-256。所示套件路径已移除 `"37.2"` 默认值，T1–T4 缺来源会报错，T0 顶层来源为 `None`。缩放计数在注入成功后增加，边界 `0.5` 和 `2` 均计入，成功恢复原状态后扣回同一组计数。新格式分块先累加分子、分母，再计算比例，这部分算术正确。见 `src/autotavern_rl/opponent_library.py:275`、`src/autotavern_rl/opponent_library.py:328`、`src/autotavern_rl/opponent_library.py:346`、`src/autotavern_rl/opponent_library.py:417`、`src/autotavern_rl/eval_r1.py:285`、`src/autotavern_rl/eval_r1.py:363`、`src/autotavern_rl/eval_suite.py:244`。

**单列额外防御代码。** `src/autotavern_rl/opponent_library.py:322` 校验自定义倍率的数量、正值和递增关系。`src/autotavern_rl/opponent_library.py:398` 拒绝缺少输出路径的 `--curves-only`。`src/autotavern_rl/eval_suite.py:155` 对所有显式传入的曲线文件强制检查来源，范围比仅对 T1–T4 强制检查略宽。

VERDICT: FIX-FIRST
