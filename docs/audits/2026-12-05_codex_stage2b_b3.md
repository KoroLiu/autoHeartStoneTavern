# Codex Red-Team Audit — Stage 2B Milestone B3 (2026-12-05)

- **Model**: OpenAI Codex CLI (`gpt-6.2-astra`, `reasoning_effort=high`, `read-only`)
- **Scope**: Stage 2B Tasks 7–8 (`configs/ppo_stage2b_*.yaml`, `docs/runbooks/stage2b-node01.md`, `scripts/audit_library.py`), `lab_guard.py` (`--init-from` passthrough & `--side-worker` shell operator guard), `docs/HANDOFF.md`, and unit tests.
- **Cap**: Max 2 rounds per `AGENTS.md` §4 (P0/P1 fixed, P2 fixed or logged to `docs/backlog.md`).

---

## Round 1 (Full Diff Review — commit `2288751`)

**Verdict: FIX-FIRST** (1 P0, 5 P1, 1 P2).

### P0
1. **只读核查可以覆盖冻结库** (`scripts/audit_library.py:358,432`): `--out` 若误填为输入库或曲线文件，会覆盖原始冻结文件。应在写入前拒绝与任一输入指向同一文件的输出路径，并用测试验证拒绝后哈希不变。

### P1
2. **按手册排队会漏评早期 checkpoint** (`docs/runbooks/stage2b-node01.md:112,127`, `configs/ppo_stage2b_run1_paper18m.yaml:58`): 4 卡 Run 1 占满配额，1 卡 `--watch --every-slim` 等到训练结束才启动，400 轮产出 16 个 slim 而 `keep_slim: 4` 会清理前 12 个。
3. **注入未发生时，核查仍会报告“宿主状态残留”** (`scripts/audit_library.py:154,164,198,441`): 若 `injected=False`，未变化字段仍被计入 `retained_host_state` 且退出码为 0。应标为核查失败（`injection_failed` + 返回 1）。
4. **缺少整个难度档也能通过核查** (`scripts/audit_library.py:258,259,448`): 曲线缺少某 tier（如 T4）时 `continue` 跳过且仍退出 0。应要求 T1 到 T4 全部存在并覆盖 `1..max_turn` 全部回合。
5. **手册会掩盖 seed 泄漏的失败退出码** (`docs/runbooks/stage2b-node01.md:61,62`): `audit_library.py` 失败后紧接执行 `artifact_sync` 会把退出码覆盖为 0。应保留失败报告并显式返回原退出码。
6. **18M 因果对照多改了采样条件** (`docs/runbooks/stage2b-node01.md:20,183,186`, `configs/ppo_stage2b_*.yaml`): Run 1 用 4 卡（128 桌/波），两个 18M 对照用 2 卡（64 桌/波），采样条件不一致。

### P2
7. **`audit_library.py` 索引未命中合并到 `-1`** (`scripts/audit_library.py:292,293`): 宜直接 `id_map[id(picked)]` 显式报错。

---

## Round 2 (Fix Verification — commit `ccb034f`, final round)

**Verdict: 6/7 CLOSED, 1 residual edge case on #1 (hard link), 0 new P0.**

- `#2` (P1) **CLOSED**: Run 1 及 18M 对照统一 `keep_slim: 16`（覆盖 400 轮全部 16 个 slim，且手册补充 VPS 回拉指令）。
- `#3` (P1) **CLOSED**: `injected=False` 时标记 `injection_failed`、`retained_host_count=0` 并返回退出码 1。
- `#4` (P1) **CLOSED**: 强制检查 T1 到 T4 及 `1..max_turn` 全部存在。
- `#5` (P1) **CLOSED**: 手册捕获 `AUDIT_RC`，上传报告后以 `(exit "$AUDIT_RC")` 保留原退出码。
- `#6` (P1) **CLOSED**: 两个 18M 因果对照改为 4 卡 × `n_games_per_rank=32`（同为 128 桌/波）。
- `#7` (P2) **CLOSED**: 改为直接 `id_map[id(picked)]`。
- `#1` (P0) **Residual edge case closed post-R2**: Codex 指出 `Path.resolve()` 无法识别同 inode 硬链接；已在后续提交补齐 `out_path.exists() and inp.exists() and out_path.samefile(inp)` 检查与硬链接回归单测（`test_audit_library_refuses_to_overwrite_input_files`），确认拒写且输入 sha256 不变。
