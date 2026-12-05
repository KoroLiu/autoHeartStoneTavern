# Stage 2A 地基实现计划（尺子、监控、回传、调度）

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 不改训练算法，搭好 Stage 2 的地基：三把尺子 v0（R1 难度档、R2 拆分 TavernBench、R3 版本互打）、全量监控、node01→VPS→本机数据回传、4 卡调度，并产出 S-200 / L-575 / L-600 / rung1_v2-875 的基线报告。

**Architecture:** 新功能尽量放进单一职责的新模块（`provenance.py`、`stats.py`、`diagnose.py`、`resource_monitor.py`、`firestone_curves.py`、`opponent_library.py`、`eval_r1.py`、`arena.py`、`eval_suite.py`、`artifact_sync.py`）；对训练核心（`ppo_train.py`、`episode_buffer.py`、`eval_bench.py`、`checkpoint.py`）只做 Codex 诊断指出的修正和监控接线。评估全部在副卡异步执行，主训练不等评估。

**Tech Stack:** Python 3 / PyTorch DDP / `taverngym` 1.1.0（37.0.2）/ `openskill`（新增，MIT）/ `pynvml`（新增，可选，回退 `nvidia-smi`）/ pytest。

**Spec:** `docs/superpowers/specs/2026-12-05-stage2-foundation-design.md`（必读，本计划只写实现决定，理由在 spec 里）。

**执行者与审阅：** 本计划由 Antigravity 执行；Claude Code 审阅每个任务；所有改动训练核心的提交在合并前由 Codex 做只读红队复审（`AGENTS.md` §4）。

## 里程碑、审阅与合并（Koro 2026-12-05 定）

| 里程碑 | 任务 | 合并后在 node01 上做 | 审阅 |
|---|---|---|---|
| M1 | 1, 2, 3, 4 | 对 S-200 / L-575 / L-600 / rung1_v2-875 跑拆分版 R2（`network` 口径），核对与归档 `decision_accuracy` 一致 | Codex |
| M2 | 5, 6, 12 | small 20 轮试跑（`SEEDSET_SMOKE`），核对新监控键 | Codex + Claude |
| M3 | 13, 14 | 旧 checkpoint 全部上传 VPS 并在本机校验；副卡调度试运行 | Codex |
| M4 | 7, 8, 9, 10, 11 | 生成曲线与 R1-v0 库，跑三把尺子 smoke | Codex + Claude |
| M5 | 15 | 按手册跑完整基线复评与剖析 | Claude 读结果 |

- **任务顺序**：按里程碑顺序做；里程碑内部按任务号。
- **每个任务**：TDD + 至少一次提交，不必等审阅就继续下一个任务。
- **每个里程碑结束**：
  1. `pytest -v` 全绿 + 隐私扫描为零；
  2. 每个里程碑最多审 2 轮。第 1 轮审完整改动（`git diff main...HEAD | codex exec -s read-only --ephemeral -`，默认 high 强度，提示词要求逐条给出 `file:line`、`P0/P1/P2` 分级和最终 `GO / FIX-FIRST`）；第 2 轮只核对第 1 轮问题的修复，提示词里附上第 1 轮的结论和修复改动，明确要求"除 P0 外不再提出新问题"；审阅原文存为 `docs/audits/<日期>_codex_stage2a_<里程碑>.md` 并提交；
  3. 只有 P0 和 P1 阻塞合并（P0 指破坏训练正确性、数据丢失或真实密钥泄露；P1 指在实际使用中会出错的真 bug）；P2 和"假设性加固"一律记进 `docs/backlog.md`，不阻塞。第 2 轮后若仍有 P1 存在争议，列出来交给 Koro 决定，不再开第 3 轮；
  4. 标有 "Claude" 的里程碑：停下来请 Koro 通知 Claude Code 审阅（看架构是否偏离设计、与 spec 是否一致），通过后再继续；
  5. 推送分支、开 PR 到 `main`，PR 正文附 Codex 审阅结论链接与"合并后在 node01 上做"的命令，**由 Koro 合并**；
  6. 合并后从新的 `main` 继续下一个里程碑（分支可沿用 `agy/stage2a`，先 rebase 到 `main`）。

## Global Constraints

- 工作树与分支：执行者自己的独立工作树，分支 `agy/stage2a`，从 `claude/stage2-design` 拉出；小步提交，每个任务至少一次提交；按上面的里程碑开 PR。
- 测试命令：conda 环境 `autoHeartStoneTavern`；`PYTHONPATH=<repo>/src`，`AUTOTAVERN_BENCH_ROOT=<AutoTavern>/tavernbench`；`pytest -v` 全绿，不跳过 DDP / 数值一致性测试。
- 不变量（`AGENTS.md` §3）：`factored: true` + `ActionFilter(move_cap=6, no_refreeze=True, cancel_cap=2)` 在 rollout 与所有评估中一致，`record()` 只在 `env.step()` 之后对未被拒动作调用；首 minibatch `max|ratio−1| < 1e-4`；先 `keep_idx` 均匀抽样再对齐；三道 rollout 保险丝（全零 mask、连续被拒、`max_wave_steps`）在每个新 rollout/评估循环里都要有。
- 模拟器固定 37.0.2：所有产物写 `sim_version = taverngym.game_version()`（应为 `37.0.2.256589`）和 `sim_source_hash = taverngym.source_hash()`。
- 隐私：仓库里零个人用户名、本机绝对路径、服务器 IP、令牌。本机数据根目录一律写 `<LOCAL_DATA_ROOT>`，代码从环境变量 `AUTOTAVERN_LOCAL_DATA_ROOT` 读；Firestone 原始数据与回放永不进 Git。
- node01：复用现有 conda 环境，不新建；新增依赖只有 `openskill`、`pynvml`（`pip install` 到现有环境）；`runs/` ≤ 15 GB。
- node01 命令模板（以后所有 PR 里的 node01 命令都照这个写）：
  - 开头先执行 `export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"` 和 `source "$AUTOTAVERN_ROOT/env_node01.sh"`；
  - 仓库在 `$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern`，拉代码用 `git pull https://ghfast.top/https://github.com/KoroLiu/autoHeartStoneTavern main`（node01 直连 GitHub 会超时）；
  - Python 用 `$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python`；
  - checkpoint 文件名格式为 `runs/<run>/checkpoints/ckpt_step_XXXXXXXX.pt`；
  - 评估命令一律带 `--push-run`，让结果自动传到 VPS。
- 评估统计口径：对比两模型一律用配对种子；同桌多 learner 按桌聚类；每个结果写样本量、95% 置信区间、种子集编号、出牌方式（主口径随机采样，同时报 joint greedy）。
- 种子集（固定，写进 `stats.py` 常量）：`SEEDSET_SELECT = 20_000`（选模用）、`SEEDSET_ACCEPT = 30_000`（验收用）、`SEEDSET_SMOKE = 40_000`（测试与试跑用）；同一种子集内第 k 局的环境种子 = 基数 + k。
- 本计划不实现：对手混合器逻辑、KL Anchor、`--init-from`、bf16、流水线（这些属于 2B，spec §5.0 "计划粒度"）。只在 `TrainConfig` 预留字段 `opponent_mix: dict | None = None`、`kl_anchor: dict | None = None`、`init_from: str | None = None`，非 None 时抛 `NotImplementedError("Stage 2B")`。

## Review Focus

1. **库席位遇到挂起选择（选英雄、发现、三连奖励）时 EndTurn 不合法** → 库席不能卡死整局：取 `mask[0]` 合法则 0，否则取第一个合法动作；连续 200 步无进展触发该局截断并计数。测试放 Task 8。
2. **评估时 checkpoint 的文本 embedding 表与配置不一致**（Stage 1 的零表被 `load_state_dict` 覆盖）→ 加载后必须报告实际生效表的覆盖率与哈希，零表时在报告里显式标 `text_emb_effective=zero`。测试放 Task 1。
3. **VPS 上传中途断网或重复上传同一文件** → 续传不重复写、校验和不符时拒收并保留旧文件。测试放 Task 13。
4. **副卡在评估中途被别人占用** → 评估工作者存好进度退出，空闲后从断点继续，已完成的题/局不重跑。测试放 Task 11 与 Task 14。
5. **R3 某个 checkpoint 架构不同（small 与 paper 混桌）** → 每个座位用自己 checkpoint 里的 `model_cfg` 建模，不能用统一 YAML。测试放 Task 10。

---

## File Structure

| 文件 | 职责 | 新建/修改 |
|---|---|---|
| `src/autotavern_rl/provenance.py` | 运行与评估的溯源清单（git、配置、模拟器、文本表、种子集、卡数） | 新建 |
| `src/autotavern_rl/stats.py` | 配对差值 CI（按桌聚类 bootstrap）、McNemar、二项 CI、种子集常量 | 新建 |
| `src/autotavern_rl/eval_bench.py` | R2：三项拆分、逐题记录、回退标记、作答视角、战斗预演口径 | 修改 |
| `src/autotavern_rl/diagnose.py` | 从游戏 JSON 抽逐回合经济与战力统计 | 新建 |
| `src/autotavern_rl/resource_monitor.py` | GPU/CPU/内存/磁盘后台采样 | 新建 |
| `src/autotavern_rl/ppo_train.py`、`episode_buffer.py` | 指标跨卡汇总、KL 判定前移、更新后 KL、被拒计数、截断 bootstrap、分段计时、诊断抽样、精简 checkpoint、预留字段 | 修改 |
| `src/autotavern_rl/checkpoint.py` | 精简 checkpoint 与保留策略 | 修改 |
| `src/autotavern_rl/firestone_curves.py` | 从 Firestone 归档算 T1–T4 逐回合目标曲线 | 新建 |
| `src/autotavern_rl/opponent_library.py` | R1-v0 库：采集、缩放、注入、库席控制 | 新建 |
| `src/autotavern_rl/eval_r1.py` | R1 评估（1 learner + 7 库席 / T0 bots） | 新建 |
| `src/autotavern_rl/arena.py` | R3 同桌互打 + OpenSkill | 新建 |
| `src/autotavern_rl/eval_suite.py` | 对单个 checkpoint 跑 R1/R2/R3 并落盘；监视模式；断点续跑 | 新建 |
| `src/autotavern_rl/artifact_sync.py` + `scripts/dashboard_receiver.py` + `scripts/pull_vps_data.py` | 分块上传、续传、配额、增量拉取 | 新建/修改 |
| `src/autotavern_rl/lab_guard.py` + `scripts/run_side_worker.sh` | 30 秒判定、副任务模式 | 修改/新建 |
| `scripts/profile_iter.py`、`docs/runbooks/stage2a-node01.md` | 耗时剖析、node01 操作手册 | 新建 |

---

### Task 1: 溯源清单 `provenance.py`

**Files:**
- Create: `src/autotavern_rl/provenance.py`
- Test: `tests/test_provenance.py`

**Interfaces:**
- Produces:
  - `text_emb_report(model: EntityTransformerPolicy) -> dict` → `{"rows": int, "nonzero_rows": int, "coverage": float, "sha256": str, "effective": "zero" | "real"}`（读 `model.card_enc.text_emb` 这个实际生效的 buffer，不读文件）
  - `build_manifest(*, kind: str, model_cfg: dict, train_cfg: dict | None, model: EntityTransformerPolicy | None, seedset: int | None, n_gpus: int | None, extra: dict | None = None) -> dict`，字段至少含 `kind, created_at, git_commit, git_dirty, sim_version, sim_source_hash, model_cfg, train_cfg, text_emb, seedset, n_gpus, hostname_hash`（主机名只存 sha256 前 12 位）
  - `write_manifest(path: Path, manifest: dict) -> None`（原子写：`.tmp` 再 `os.replace`）

- [ ] **Step 1: 写失败测试**

```python
def test_text_emb_report_detects_zero_table(tiny_model_zero_text):
    r = text_emb_report(tiny_model_zero_text)
    assert r["effective"] == "zero" and r["nonzero_rows"] == 0 and r["coverage"] == 0.0

def test_text_emb_report_after_load_state_dict_reflects_checkpoint(tiny_model_real_text, zero_state_dict):
    tiny_model_real_text.load_state_dict(zero_state_dict)
    assert text_emb_report(tiny_model_real_text)["effective"] == "zero"   # Review Focus 2

def test_manifest_has_sim_version_and_no_raw_hostname(tiny_model_zero_text):
    m = build_manifest(kind="eval", model_cfg={}, train_cfg=None, model=tiny_model_zero_text, seedset=30_000, n_gpus=1)
    assert m["sim_version"].startswith("37.0.2") and len(m["hostname_hash"]) == 12
    assert socket.gethostname() not in json.dumps(m)
```
（`tiny_model_*` 夹具用 `configs/model_small.yaml` 的结构、`d_model=32, n_layers=1` 构建，放 `tests/conftest.py`，后续任务复用。）

- [ ] **Step 2: 运行，确认失败**：`pytest tests/test_provenance.py -v` → FAIL（模块不存在）
- [ ] **Step 3: 实现上述三个函数**。`git_commit` 用 `git rev-parse HEAD`，失败时为 `"unknown"`；`git_dirty` 用 `git status --porcelain` 是否非空。
- [ ] **Step 4: 运行，确认通过**：同上 → PASS
- [ ] **Step 5: 提交** `feat(provenance): run/eval manifest with effective text-emb report`

---

### Task 2: 统计工具 `stats.py`

**Files:**
- Create: `src/autotavern_rl/stats.py`
- Test: `tests/test_stats.py`

**Interfaces:**
- Produces:
  - 常量 `SEEDSET_SELECT = 20_000`, `SEEDSET_ACCEPT = 30_000`, `SEEDSET_SMOKE = 40_000`；`seed_for(seedset: int, k: int) -> int`
  - `paired_diff_ci(a: np.ndarray, b: np.ndarray, cluster: np.ndarray | None = None, n_boot: int = 10_000, alpha: float = 0.05, rng_seed: int = 0) -> dict` → `{"mean_diff", "lo", "hi", "n", "n_clusters"}`；`a[i]`、`b[i]` 是同一种子（同一桌）上两模型的名次；有 `cluster` 时按簇重采样
  - `mean_ci(x: np.ndarray, cluster: np.ndarray | None = None, ...) -> dict` → `{"mean", "lo", "hi", "n", "n_clusters"}`
  - `mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict` → `{"b01", "b10", "p_value"}`（精确二项检验）
  - `binom_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]`（Wilson）

- [ ] **Step 1: 写失败测试**

```python
def test_paired_identical_gives_zero_interval():
    x = np.array([1, 3, 5, 2, 8, 4]); r = paired_diff_ci(x, x)
    assert r["mean_diff"] == 0 and r["lo"] == 0 and r["hi"] == 0

def test_cluster_bootstrap_wider_than_iid_for_correlated_seats():
    rng = np.random.default_rng(0); tables = np.repeat(np.arange(64), 4)
    shift = np.repeat(rng.normal(0, 2, 64), 4); a = shift + rng.normal(0, .1, 256); b = a - 0.3
    assert (paired_diff_ci(a, b + shift*0, cluster=tables)["n_clusters"] == 64)
    iid = mean_ci(a); clu = mean_ci(a, cluster=tables)
    assert (clu["hi"] - clu["lo"]) > 1.5 * (iid["hi"] - iid["lo"])

def test_mcnemar_counts_and_symmetry():
    a = np.array([1,1,0,0,1,0], bool); b = np.array([1,0,1,0,0,0], bool)
    r = mcnemar(a, b); assert (r["b01"], r["b10"]) == (1, 2) and 0 < r["p_value"] <= 1

def test_seed_for_disjoint_sets():
    assert seed_for(SEEDSET_SELECT, 9_999) < SEEDSET_ACCEPT
```
- [ ] **Step 2: 运行确认失败** → FAIL
- [ ] **Step 3: 实现**（纯 numpy + `scipy.stats.binomtest`；环境里已有 scipy 则用之，否则手写精确二项尾概率）
- [ ] **Step 4: 运行确认通过** → PASS
- [ ] **Step 5: 提交** `feat(stats): paired/clustered CIs, McNemar, seed sets`

---

### Task 3: R2 拆分口径 TavernBench（`eval_bench.py`）

**Files:**
- Modify: `src/autotavern_rl/eval_bench.py:26-262`（`_answer_state_task`、`evaluate_tavernbench`）
- Test: `tests/test_eval_bench_split.py`

**Interfaces:**
- Consumes: Task 1 `build_manifest`、Task 2 `binom_ci`
- Produces:
  - 常量 `POLICY_MAP = frozenset({"D2","D4","N1","N2"})`、`ENGINE_COMBAT = _COMBAT_SCENARIOS`、`LOOKAHEAD_SCENARIOS = frozenset({*(f"{c}{k}" for c in "POT" for k in range(1,6)), "E3","D3","D5"})`；`VALUE_RANK` = 其余决策场景
  - `evaluate_tavernbench(..., mode: str = "network", lookahead_sims: int = 256, value_readout: str = "scalar", out_items: Path | None = None) -> dict`：`mode ∈ {"network","lookahead"}`；`value_readout ∈ {"scalar","placement"}`（`placement` = 用 `placement_head` 的 softmax 算期望名次，取期望名次最小者）
  - 返回值保留原有全部键（历史可比），新增 `"groups": {"policy_map"|"value_rank"|"engine_combat": {"correct","n","acc","acc_lo","acc_hi","graded"}}`、`"fallback_count": int`、`"mode"`, `"value_readout"`
  - 每题记录（写 `out_items` 为 JSONL）：`{"id","scenario","group","seat","n_candidates","n_legal","n_applied","n_ties","scores": list[float],"answer","correct","graded","fallback": bool,"latency_s"}`

- [ ] **Step 1: 写失败测试**（用 `AUTOTAVERN_BENCH_ROOT` 的 eval 集，`max_per_scenario=1`，随机初始化 tiny model）

```python
def test_groups_partition_all_scenarios(bench_root, tiny_model):
    r = evaluate_tavernbench(tiny_model, adapter, bench_root, max_per_scenario=1)
    g = r["groups"]; assert g["policy_map"]["n"] == 4 and g["engine_combat"]["n"] == 7 and g["value_rank"]["n"] == 19

def test_split_does_not_change_legacy_totals(bench_root, tiny_model):
    r = evaluate_tavernbench(tiny_model, adapter, bench_root, max_per_scenario=1)
    assert set(r) >= {"decision_accuracy","full_play_accuracy","micro_full_play_accuracy","by_scenario"}

def test_all_illegal_map_marks_fallback(monkeypatch, tiny_model):
    # 构造 map 全部动作在 mask 中非法的行（monkeypatch _observe_game 返回全 False mask）
    item = _answer_state_task_with_record("N1", fake_row_all_illegal, tiny_model, ...)
    assert item["fallback"] is True and item["n_legal"] == 0

def test_seat_read_from_row_for_value_tasks(...):
    # options 行带 "seat": 3 → _state_value 以 seat=3 调用
    ...
    assert called_seats == {3}

def test_lookahead_mode_only_on_lookahead_scenarios(bench_root, tiny_model):
    r = evaluate_tavernbench(tiny_model, adapter, bench_root, max_per_scenario=1, mode="lookahead", lookahead_sims=16, out_items=tmp/"i.jsonl")
    rows = [json.loads(l) for l in open(tmp/"i.jsonl")]
    assert all(x["scenario"] in LOOKAHEAD_SCENARIOS for x in rows if x.get("lookahead"))
```
- [ ] **Step 2: 运行确认失败** → FAIL
- [ ] **Step 3: 实现**
  - 把 `_answer_state_task` 改为返回 `(answer_obj, record_dict)`；初值 `best_score=-1e30` 的回退路径置 `fallback=True`（不改变选出的答案，只标记）。
  - 视角：所有家族都用 `int(st_row.get("seat", 0))`。
  - `mode="lookahead"` 且场景在 `LOOKAHEAD_SCENARIOS`：对每个候选用 `tb_engine.apply_ops` 后 `tb_engine.preview(g, a=seat, b=<题目状态里该 seat 的配对对手>, n=lookahead_sims)`，打分 `win - loss`，平分时比较 `-dmg_taken`；配对对手从游戏 JSON 的 `players[seat].next_opponent` 读，缺失时用 `1 if seat == 0 else 0`，并在记录里写 `opponent_source`。其余场景照旧走网络。
  - 引擎作答的 B1–B6/R2 记 `group="engine_combat"`，不另造网络答案。
- [ ] **Step 4: 运行确认通过**；再跑全量 288 题对照：对同一随机 tiny model，`mode="network"` 的 `decision_accuracy` 与改动前 `git stash` 版本完全相同 → PASS
- [ ] **Step 5: 提交** `feat(eval_bench): R2 three-group split, per-item records, fallback flag, lookahead mode`

---

### Task 4: 逐回合诊断 `diagnose.py`

**Files:**
- Create: `src/autotavern_rl/diagnose.py`
- Test: `tests/test_diagnose.py`

**Interfaces:**
- Produces:
  - `turn_snapshot(game_json: dict, seat: int) -> dict` → `{"turn","tier","gold","health","armor","alive","n_board","board_atk","board_hp","board_stats"}`（`board_stats = Σ(atk+hp)`；字段取自 `game["players"][seat]`，`game = json.loads(env.save(i))["game"]`，若为字符串再 `json.loads`）
  - `class TurnStatsAccumulator`：`add(snapshot: dict, *, unspent_gold_at_end: int | None = None, actions_this_turn: int | None = None, move_undo: int | None = None, sell_opportunity: bool | None = None, sold: bool | None = None) -> None`；`summary(max_turn: int = 15) -> dict[int, dict]`（每回合 mean/median/n）；`to_jsonl(path: Path) -> None`
  - `move_undo_count(moves: list[tuple[int,int]]) -> int`：同一回合内 `(i→j)` 后紧跟 `(j→i)` 计 1 次撤销

- [ ] **Step 1: 写失败测试**

```python
def test_turn_snapshot_reads_board_stats():
    env = taverngym.BatchEnv(n_games=1, seed=SEEDSET_SMOKE, controlled=(0,), threads=1)
    _advance_random_legal(env, steps=300)
    snap = turn_snapshot(_game_json(env, 0), seat=0)
    assert snap["board_stats"] == sum(m["atk"] + m["hp"] for m in _game_json(env,0)["players"][0]["board"])
    assert 1 <= snap["tier"] <= 7 and snap["turn"] >= 1

def test_move_undo_detection():
    assert move_undo_count([(0,1),(1,0),(2,3),(3,4)]) == 1

def test_summary_median_and_counts():
    acc = TurnStatsAccumulator()
    for v in (10, 20, 90): acc.add({"turn": 3, "board_stats": v, "tier": 2, "gold": 0, "health": 30, "armor": 0, "alive": True, "n_board": 3, "board_atk": 0, "board_hp": 0})
    s = acc.summary()[3]; assert s["board_stats"]["median"] == 20 and s["n"] == 3
```
- [ ] **Step 2: 运行确认失败** → FAIL
- [ ] **Step 3: 实现**
- [ ] **Step 4: 运行确认通过** → PASS
- [ ] **Step 5: 提交** `feat(diagnose): per-turn economy and board-strength snapshots`

---

### Task 5: 训练核心修正与监控接线（`ppo_train.py`、`episode_buffer.py`）

> 训练核心改动：合并前必须过 Codex 红队复审。

**Files:**
- Modify: `src/autotavern_rl/ppo_train.py:52-100`（`TrainConfig` 新字段）、`:224-510`（`ppo_update_step`）、`:815-880`（记录）
- Modify: `src/autotavern_rl/episode_buffer.py:96-373`
- Test: `tests/test_stage2a_train_fixes.py`

**Interfaces:**
- Consumes: Task 4 `turn_snapshot`, `TurnStatsAccumulator`
- Produces（`metrics.jsonl` 新键，后续任务与面板读取）：
  - 跨卡汇总：`policy_loss, value_loss, placement_loss, placement_acc, entropy, type_entropy, target_entropy, clip_frac` 改为所有 rank 的 `all_reduce(AVG)`；另存 `per_rank: {"<rank>": {同名键}}`
  - `kl_pre_step_max`（本轮各 minibatch 更新前 KL 的最大值）、`kl_post_update`（更新完成后在本轮对齐样本上用新策略对旧 logprob 重算的 KL，跨卡平均）
  - `rejected_actions`, `rejected_rate`, `filter_cap_hits`
  - `t_env_step, t_obs_encode, t_inference, t_rollout_other, t_backward, t_optimizer, t_ddp_sync`（秒，rank 0；另在 `per_rank` 存各卡）
  - `adv_by_type: {"<action_group>": {"mean","std","n"}}`、`cond_entropy_by_type: {"<action_group>": float}`
  - `diag_turns: {"<turn>": {...}}`（训练对局抽样诊断，见下）
  - `value_calib: {"<bucket>": {"v_mean","lambda_ret_mean","mc_ret_mean","n"}}`（每 10 轮一次）
  - `truncated_bootstrap_source`、`truncated_bootstrap_zero`
- `TrainConfig` 新字段：`diag_sample_frac: float = 0.05`、`slim_every_iters: int = 25`、`keep_slim: int = 4`、`opponent_mix: dict | None = None`、`kl_anchor: dict | None = None`、`init_from: str | None = None`、`timing_breakdown: bool = True`
- `collect_complete_episodes(..., diag_sample_frac: float = 0.0, diag_rng_seed: int = 0)`：`RolloutBatch.stats` 新增 `rejected_actions`（已有，改为一定输出）、`filter_cap_hits`、`timing`（dict）、`diag`（`TurnStatsAccumulator.summary()` 结果）

- [ ] **Step 1: 写失败测试**

```python
def test_kl_breaker_checks_before_optimizer_step(monkeypatch):
    # 构造第一个 minibatch 的 KL 远超 kl_abort_mult*target_kl 的批次
    params_before = _snapshot_params(model)
    out = ppo_update_step(model, opt, huge_kl_batch, adapter, cfg, device)
    assert out["kl_aborted"] == 1.0 and _params_equal(params_before, model)   # 熔断时不执行这一步

def test_update_metrics_are_rank_averaged_and_per_rank_kept(ddp_two_proc):
    rec = ddp_two_proc(run_one_update_with_rank_dependent_loss)
    assert rec["value_loss"] == pytest.approx(np.mean([rec["per_rank"]["0"]["value_loss"], rec["per_rank"]["1"]["value_loss"]]))

def test_first_minibatch_ratio_invariant_still_holds(toy_batch):
    assert ppo_update_step(model, opt, toy_batch, adapter, cfg, device)["first_mb_ratio_max_err"] < 1e-4

def test_truncation_bootstraps_from_successor_value(monkeypatch, smoke_runner, value_probe_model):
    # value_probe_model 对每个观测返回可区分的 V（如回合号*0.01+步数*1e-4）；monkeypatch max_wave_steps=50 触发截断
    b = collect_complete_episodes(smoke_runner, value_probe_model, adapter, 64, device, max_wave_steps=50)
    # 截断 slot 的 bootstrap 必须等于"最后一次动作之后"那个观测的 V，而不是 values[-1]（最后一次动作之前）
    assert b.stats["truncated_bootstrap_source"] == "successor"
    assert value_probe_model.calls_after_last_action >= 1

def test_value_calibration_by_steps_to_end(smoke_runner, tiny_model):
    b = collect_complete_episodes(smoke_runner, tiny_model, adapter, 512, device, calib=True)
    cal = b.stats["value_calib"]            # 桶：离终局 0-24, 25-49, 50-99, 100-199, 200+ 步
    assert set(cal) == {"0-24","25-49","50-99","100-199","200+"} and all({"v_mean","lambda_ret_mean","mc_ret_mean","n"} <= set(x) for x in cal.values())

def test_rollout_stats_include_rejections_timing_and_diag(smoke_runner, tiny_model):
    b = collect_complete_episodes(smoke_runner, tiny_model, adapter, 512, device, diag_sample_frac=1.0)
    assert {"rejected_actions","filter_cap_hits","timing","diag"} <= set(b.stats)
    assert set(b.stats["timing"]) >= {"env_step","obs_encode","inference"}

def test_reserved_stage2b_fields_raise():
    with pytest.raises(NotImplementedError): run_training(..., train_cfg=replace(cfg, kl_anchor={"coef":0.1}), ...)
```
- [ ] **Step 2: 运行确认失败** → FAIL
- [ ] **Step 3: 实现**
  - KL 熔断：在 `optimizer.step()` 之前对本 minibatch 的 `global_step_kl` 做判定；超阈则 `optimizer.zero_grad()`、置 `kl_aborted` 并 `break`。`target_kl` 语义写进 `TrainConfig` 注释：仅作为熔断阈值的基数，不做常规早停。
  - 截断 bootstrap：在 `_finalize_slot(..., placement=0)` 的三个保险丝路径里，对该 slot 先 `observe` 拿到当前（后继）状态，用模型算 V 传入 `bootstrap_value`；拿不到观测（全零 mask）时用 0.0 并在 `stats["truncated_bootstrap_zero"]` 计数。
  - 诊断抽样：每波按 `diag_rng_seed + wave_idx` 抽 `diag_sample_frac` 的 slot，在每次该 slot 的回合号（`features[F_TURN]`）变化时调用 `env.save(i)` → `turn_snapshot`；回合结束时记录未花金币与本回合动作数、Move 撤销次数。
  - 分段计时：`time.perf_counter()` 包住 `env.step`、`adapter.encode_batch`、`raw_model.act`、`loss.backward`、`optimizer.step`、DDP `all_reduce` 段。
  - `adv_by_type`、`cond_entropy_by_type`：用 `count_action_groups` 的分组 LUT 在更新时按组聚合（跨卡 SUM 后算 mean/std）。
  - 信用分配校准（spec §5.2）：`collect_complete_episodes(..., calib: bool = False)`；`ppo_train` 在 `iteration % 10 == 0` 时传 `calib=True`，按"离终局步数"分桶（`0-24, 25-49, 50-99, 100-199, 200+`）统计 V、λ-return、实际蒙特卡洛回报的均值与样本数，写入记录键 `value_calib`（跨卡 SUM 后求均值）。
- [ ] **Step 4: 运行确认通过**：`pytest tests/test_stage2a_train_fixes.py tests/test_episode_buffer.py tests/test_episode_buffer_ddp.py tests/test_ppo_toy_env.py -v` → PASS
- [ ] **Step 5: 提交** `fix(train): pre-step KL breaker, rank-averaged metrics, successor bootstrap; feat: timing/rejection/diag telemetry`

---

### Task 6: 资源采样 `resource_monitor.py`

**Files:**
- Create: `src/autotavern_rl/resource_monitor.py`
- Modify: `src/autotavern_rl/ppo_train.py`（rank 0 启停）
- Test: `tests/test_resource_monitor.py`

**Interfaces:**
- Produces:
  - `class ResourceMonitor(threading.Thread)`：`__init__(self, out_path: Path, interval_s: float = 10.0, gpu_ids: list[int] | None = None, sampler: Callable[[], dict] | None = None)`；`stop() -> None`；`window_summary() -> dict`（自上次调用以来每卡 util/mem/power/temp 的 mean 与 max、CPU%、RSS、磁盘余量 GB）
  - 每次采样写一行 `resources.jsonl`：`{"t", "gpus": [{"id","util","mem_used_mb","mem_total_mb","power_w","temp_c","foreign_pids": int}], "cpu_pct", "rss_gb", "disk_free_gb"}`
  - `ppo_train` 每轮把 `window_summary()` 写入记录的 `resources` 键
- [ ] **Step 1: 写失败测试**（注入假 `sampler`，`interval_s=0.01`，跑 0.1 秒）：断言行数 ≥ 3、`window_summary()["gpus"][0]["util_max"]` 等于注入的最大值、`stop()` 后线程退出
- [ ] **Step 2: 运行确认失败** → FAIL
- [ ] **Step 3: 实现**：默认 sampler 先试 `pynvml`，导入失败回退解析 `nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader,nounits`；无 GPU 时 `gpus=[]` 不报错；`foreign_pids` 复用 `lab_guard.parse_nvidia_smi_outputs`
- [ ] **Step 4: 运行确认通过** → PASS
- [ ] **Step 5: 提交** `feat(monitor): background GPU/CPU/disk sampling into resources.jsonl`

---

### Task 7: Firestone 目标曲线 `firestone_curves.py`

**Files:**
- Create: `src/autotavern_rl/firestone_curves.py`
- Test: `tests/test_firestone_curves.py`（用 `tests/fixtures/firestone_mini/` 小样例，手造，不放真实数据）

**Interfaces:**
- Produces:
  - `TIER_TO_MMR = {"T1": 100, "T2": 25, "T3": 10, "T4": 1}`
  - `load_tier_curves(archive_dir: Path, period: str = "last-patch", max_turn: int = 15) -> dict[str, dict[int, float]]`：对每档读 `stats/<period>/hero-stats_mmr-<m>.json`，按英雄 `dataPoints` 加权平均 `warbandStats[{turn, averageStats}]`，缺回合时对数空间线性插值
  - `write_curves(out: Path, curves: dict, meta: dict) -> None`：写 `{"curve_source": "37.2", "period", "fetched_at", "archive_sha256", "curves"}`
  - CLI：`python -m autotavern_rl.firestone_curves --archive <LOCAL_DATA_ROOT>/firestone/2026-12-05 --out <run-or-data-dir>/curves_37.2.json`
- [ ] **Step 1: 写失败测试**：两英雄 `dataPoints` 1 和 3、第 5 回合 `averageStats` 10 和 30 → 加权 25；缺第 6 回合时插值落在第 5、7 回合之间；`curve_source=="37.2"`
- [ ] **Step 2–4:** 失败 → 实现 → 通过
- [ ] **Step 5: 提交** `feat(curves): per-tier per-turn target curves from Firestone archive`

（旧版本回放的核对与修正属于 R1-v1，在 2B 计划里做。）

---

### Task 8: R1-v0 对手库 `opponent_library.py`

**Files:**
- Create: `src/autotavern_rl/opponent_library.py`
- Test: `tests/test_opponent_library.py`

**Interfaces:**
- Consumes: Task 4 `turn_snapshot`、Task 7 曲线 JSON
- Produces:
  - `LibraryEntry = TypedDict("LibraryEntry", {"turn": int, "board": list[dict], "hand": list[dict], "tier": int, "source_seed": int, "source_seat": int, "board_stats": int})`
  - `collect_entries(n_games: int, seed_base: int, threads: int = 8, max_turn: int = 15) -> list[LibraryEntry]`：跑引擎 bots 自对局（`controlled=()` 或仅为采集控制 1 席随机合法动作），每局每回合进入战斗前用 `env.save` 抽每个存活 bot 席的阵容与手牌
  - `split_train_exam(entries, exam_frac: float = 0.2) -> tuple[list, list]`：按 `sha256(f"{source_seed}")` 稳定切分（spec §5.1 防泄漏）
  - `scale_entry(entry: LibraryEntry, target: float, sigma: float, rng: np.random.Generator) -> tuple[LibraryEntry, float]`：目标 = `target * exp(N(0, sigma))`，缩放 `scale = clip(goal / board_stats, 1/50, 50)`，对每个随从 `atk/hp/max_hp/peak_*` 取 `max(1, round(x*scale))`；设 `pool_copies=0`；返回缩放后的条目与 scale
  - `class LibrarySeatController`：`__init__(self, entries_by_turn: dict[int, list[LibraryEntry]], curve: dict[int, float], sigma: float, seed: int)`；`on_turn_start(env: taverngym.BatchEnv, slot: int, seats: list[int], turn: int) -> dict`（对每个库席：读 `env.save(slot)`，抽最接近目标的 k=8 条之一并缩放，把该席 `board`/`hand` 替换，`env.load(slot, state)`；返回 `{"scales": [...], "board_stats": [...]}` 供记录）；`act(mask_row: np.ndarray) -> int`（`mask_row[0]` 合法返回 0，否则第一个合法动作）
  - `save_library(path: Path, entries, meta) / load_library(path) -> (entries, meta)`（JSONL.gz，meta 含 `sim_version`、`curve_source`、`split`）
- [ ] **Step 1: 写失败测试**

```python
def test_split_is_stable_and_disjoint():
    e = _fake_entries(seeds=range(500)); tr, ex = split_train_exam(e)
    assert not ({x["source_seed"] for x in tr} & {x["source_seed"] for x in ex})
    assert split_train_exam(e)[1] == ex and 0.15 < len(ex)/len(e) < 0.25

def test_scale_hits_target_without_noise():
    ent, s = scale_entry(_entry(board_stats=40), target=80.0, sigma=0.0, rng=np.random.default_rng(0))
    assert sum(m["atk"]+m["hp"] for m in ent["board"]) == pytest.approx(80, rel=0.1) and all(m["pool_copies"] == 0 for m in ent["board"])

def test_injection_round_trip_is_legal():
    env = taverngym.BatchEnv(n_games=1, seed=SEEDSET_SMOKE, controlled=tuple(range(8)), threads=1)
    ctl = LibrarySeatController(_entries_by_turn(), curve={t: 30.0*t for t in range(1,16)}, sigma=0.0, seed=0)
    _play_until_turn(env, 3, ctl, learner_seat=0); info = ctl.on_turn_start(env, 0, seats=list(range(1,8)), turn=3)
    g = json.loads(env.save(0)); assert env.observe()["action_mask"][0].any()   # 注入后仍有合法动作
    assert all(abs(b - 90) / 90 < 0.25 for b in info["board_stats"])

def test_library_seat_never_deadlocks_on_pending_choice():      # Review Focus 1
    mask = np.zeros(245, bool); mask[30] = True                    # 只有 Choose 合法
    assert LibrarySeatController(...).act(mask) == 30
```
- [ ] **Step 2–4:** 失败 → 实现 → 通过（注入后若引擎拒绝 `load` 或首个 `observe` 全零 mask，回退为不注入并计数 `inject_fail`）
- [ ] **Step 5: 提交** `feat(library): R1-v0 bot-sourced entries, stable split, scaling, seat injection`

---

### Task 9: R1 评估 `eval_r1.py`

**Files:**
- Create: `src/autotavern_rl/eval_r1.py`
- Test: `tests/test_eval_r1.py`

**Interfaces:**
- Consumes: Task 2（种子集、CI）、Task 4（诊断）、Task 8（`LibrarySeatController`、`load_library`）、现有 `ActionFilter`、`evaluate_vs_bots` 的保险丝写法
- Produces:
  - `evaluate_r1(model, adapter, *, tier: str, library_path: Path | None, curves: dict | None, n_games: int = 512, seedset: int, decoding: str = "sample", device, threads: int = 8, out_games: Path | None = None) -> dict`
    - `tier="T0"`：1 learner + 7 引擎 bots（复用 `evaluate_vs_bots` 的循环，但座位按 `k % 8` 轮换，种子 = `seed_for(seedset, k)`）
    - `tier∈{T1..T4}`：8 席全 `controlled`，learner 座位 `k % 8`，其余 7 席由 `LibrarySeatController` 控制（考试库 + 该档曲线，`sigma=0.25`，`seed=seed_for(seedset,k)`）
    - `decoding ∈ {"sample","greedy"}`（greedy = joint argmax）
    - 返回 `{"tier","decoding","n","avg_placement": mean_ci 结果,"top1","top4","truncated","inject_fail","diag": TurnStatsAccumulator.summary(),"manifest": build_manifest(...)}`；`out_games` 写每局 `{"k","seed","seat","placement","truncated"}`
  - `compare_r1(games_a: Path, games_b: Path) -> dict`：按 `k` 配对调用 `paired_diff_ci`
- [ ] **Step 1: 写失败测试**：`n_games=16, tier="T0"` 与 `tier="T1"`（小库夹具）各跑通；同一模型同种子集跑两次，`out_games` 的名次逐局一致（`decoding="greedy"`）；座位覆盖 0–7；`compare_r1` 对同一文件给出 `mean_diff == 0`
- [ ] **Step 2–4:** 失败 → 实现 → 通过（三道保险丝必须在新循环里，测试 `test_r1_loop_has_fuses` 用 monkeypatch 制造全零 mask 断言局被截断计数而不是挂起）
- [ ] **Step 5: 提交** `feat(eval_r1): tiered library exam with paired seeds and seat rotation`

---

### Task 10: R3 版本互打 `arena.py`

**Files:**
- Create: `src/autotavern_rl/arena.py`
- Modify: `pyproject.toml`（依赖加 `openskill>=5`）
- Test: `tests/test_arena.py`

**Interfaces:**
- Consumes: Task 2、`eval_bench._resolve_model_cfg_for_ckpt`
- Produces:
  - `load_policy(ckpt: Path, device) -> tuple[EntityTransformerPolicy, ObsAdapter, dict]`：每个 checkpoint 用自己 state 里的 `model_cfg` 建模（Review Focus 5）
  - `play_tables(policies: dict[str, Policy], n_tables: int, seedset: int, decoding: str = "sample", device, threads: int = 8, out_tables: Path | None = None) -> list[dict]`：每桌从 `policies` 抽 8 个名字（不足 8 个则有放回，记录重复），座位按 `k` 轮换；8 席全 `controlled`，每席用对应模型批量推理；每桌记录 `{"k","seed","seats": {seat: name},"placements": {name_or_seat: place}}`
  - `rate(tables: list[dict], prior: dict | None = None) -> dict[str, dict]`：`openskill.models.PlackettLuce`，返回 `{name: {"mu","sigma","conservative": mu-3*sigma,"n_games"}}`
  - `HELD_OUT = ("S-200", "L-575", "rung1_v2-875")`（spec §5.1 R3 留出参照，写成常量并在 2B 对手池加载时断言不被使用）
- [ ] **Step 1: 写失败测试**：两个不同结构的 tiny checkpoint（`d_model` 32 与 48）同桌跑 4 桌不报错；`rate` 对"A 总是第 1、B 总是第 8"的合成数据给出 `mu_A > mu_B`；同种子 greedy 下桌面结果可复现
- [ ] **Step 2–4:** 失败 → 实现 → 通过
- [ ] **Step 5: 提交** `feat(arena): R3 mixed-version tables with OpenSkill ratings`

---

### Task 11: 评估套件与评估工作者 `eval_suite.py`

**Files:**
- Create: `src/autotavern_rl/eval_suite.py`
- Test: `tests/test_eval_suite.py`

**Interfaces:**
- Consumes: Tasks 1, 3, 9, 10；Task 13 `upload_file`
- Produces:
  - CLI：`python -m autotavern_rl.eval_suite --ckpt <path> --name <label> --out <run>/evals --seedset accept|select|smoke --r1-tiers T0,T1,T2,T3,T4 --r1-games 512 --r2 network,lookahead --r3-pool <dir_or_list> --r3-tables 256 --decoding sample,greedy [--library <exam.jsonl.gz>] [--curves <curves.json>] [--upload]`
  - `--watch <run>/checkpoints --every-slim`：轮询新的精简 checkpoint，逐个评估
  - 输出目录 `evals/<name>/`：`manifest.json`、`r1_<tier>_<decoding>.json` + `_games.jsonl`、`r2_<mode>.json` + `_items.jsonl`、`r3.json` + `_tables.jsonl`、`summary.json`
  - 断点续跑：每个子结果写完即落盘，`summary.json` 记录完成清单；重启时跳过已完成子项（Review Focus 4）；收到 `SIGTERM` 时完成当前一局/一题后保存退出
- [ ] **Step 1: 写失败测试**：smoke 配置跑完生成全部文件；在 R1 之后注入 `SIGTERM`，重启后 R1 文件的 mtime 不变、R2/R3 补齐
- [ ] **Step 2–4:** 失败 → 实现 → 通过
- [ ] **Step 5: 提交** `feat(eval_suite): one-shot and watch-mode R1/R2/R3 evaluation with resume`

---

### Task 12: 精简 checkpoint 与保留策略（`checkpoint.py`）

**Files:**
- Modify: `src/autotavern_rl/checkpoint.py:37-100`、`src/autotavern_rl/ppo_train.py`（每 `slim_every_iters` 调用）
- Test: `tests/test_checkpoint_guard.py`（追加）

**Interfaces:**
- Produces:
  - `CheckpointManager.save_slim(step: int, model_state: dict, model_cfg: dict, meta: dict) -> Path` → `checkpoints/slim_step_XXXXXXXX.pt`，内容 `{"model": ..., "model_cfg": ..., "meta": ...}`（不含优化器）
  - `CheckpointManager.prune_slim(keep: int, uploaded: Callable[[Path], bool]) -> list[Path]`：只删除 `uploaded(p)` 为真的旧精简版，保留最近 `keep` 个
  - `ppo_train` 存精简版后调用 Task 13 `upload_file(..., category="ckpt")`，成功后在 `checkpoints/.uploaded` 记录文件名
- [ ] **Step 1: 写失败测试**：精简版能被 `eval_bench._resolve_model_cfg_for_ckpt` 正确还原结构；未上传的旧精简版不会被删；磁盘守卫在估算超限时抛 `DiskGuardError`
- [ ] **Step 2–4:** 失败 → 实现 → 通过
- [ ] **Step 5: 提交** `feat(checkpoint): slim policy-only checkpoints with upload-gated pruning`

---

### Task 13: VPS 分块上传与增量拉取

**Files:**
- Create: `src/autotavern_rl/artifact_sync.py`
- Modify: `scripts/dashboard_receiver.py`（新接口）、`scripts/pull_vps_data.py`（`--what`）
- Test: `tests/test_artifact_sync.py`（起本地 receiver 线程）

**Interfaces:**
- Produces:
  - 接收端：`POST /upload_chunk?run=&category=&name=&offset=&total=&sha256=`（单块 ≤ 8 MiB，沿用现有 token 校验与 `_MAX_BODY_BYTES`）；`POST /upload_commit?run=&category=&name=&sha256=`（全文件校验通过才从 `.part` 原子改名）；`GET /api/files?run=` 列表 `{name, category, size, sha256, mtime}`；`GET /files/<run>/<category>/<name>` 下载；磁盘余量 < 5 GB 时拒收返回 507 并走现有告警
  - `category ∈ {"metrics","evals","diagnose","resources","ckpt","manifest"}`；路径只允许 `[A-Za-z0-9._-]`，拒绝 `..`
  - 客户端：`upload_file(path: Path, run: str, category: str, *, base_url: str | None = None, token: str | None = None, chunk_bytes: int = 8 << 20) -> bool`（先 `GET` 已有 `.part` 偏移续传；sha256 不符重传）；`upload_dir(dir: Path, run: str, category: str) -> dict`
  - 拉取：`pull_vps_data.py --run X --what metrics,evals,diagnose,resources,ckpt --out-dir <LOCAL_DATA_ROOT>/runs`（按 sha256 增量）
- [ ] **Step 1: 写失败测试**：72 MB 随机文件分块上传后 sha256 一致；第 3 块后中断再调用，只补传剩余块（统计请求数）；篡改一块导致 commit 被拒且旧文件保留（Review Focus 3）；`name="../x"` 被拒
- [ ] **Step 2–4:** 失败 → 实现 → 通过
- [ ] **Step 5: 提交** `feat(sync): chunked resumable artifact upload to VPS and incremental pull`

---

### Task 14: 4 卡调度与副任务模式（`lab_guard.py`）

**Files:**
- Modify: `src/autotavern_rl/lab_guard.py:100-450`、`configs/lab_guard.yaml`
- Create: `scripts/run_side_worker.sh`
- Test: `tests/test_lab_guard.py`（追加）

**Interfaces:**
- Produces:
  - `configs/lab_guard.yaml` 新键：`idle_poll_s: 30`、`idle_confirm_polls: 2`、`max_gpus_total: 4`、`side_worker_yield: true`
  - `lab_guard` CLI 新增 `--side-worker --cmd "<python -m ...>"`：取空闲卡（总占用不超过 `max_gpus_total`，计入本用户正在运行的主训练卡数），启动子进程；检测到外来进程时对子进程发 `SIGTERM`、等待最多 120 秒、记录 `yielded` 状态，然后回到等待空闲，空闲后用同一命令重启（`eval_suite` 自带断点续跑）
  - 主训练行为不变（只告警），`--wait-poll-s` 默认改为读 `idle_poll_s`
- [ ] **Step 1: 写失败测试**（注入假 `query_gpus`）：第一次轮询空闲、第二次被占 → 不判定空闲；连续两次空闲 → 判定；主训练占 2 卡时副任务最多拿 2 卡；副任务遇到外来进程 → 子进程收到 SIGTERM 且状态记为 `yielded`，之后空闲时重启
- [ ] **Step 2–4:** 失败 → 实现 → 通过
- [ ] **Step 5: 提交** `feat(lab_guard): 30s double-check idle, 4-GPU cap, preemptible side workers`

---

### Task 15: 耗时剖析、node01 手册与基线复评

**Files:**
- Create: `scripts/profile_iter.py`、`docs/runbooks/stage2a-node01.md`、`results/stage2a_baselines/README.md`
- Test: `tests/test_profile_iter.py`（CPU 上 1 轮 tiny 配置能产出报告）

**Interfaces:**
- Consumes: 全部前序任务
- Produces:
  - `python scripts/profile_iter.py --model-cfg ... --train-cfg ... --iters 3 --out <dir>`：`torch.profiler` + Task 5 分段计时，输出 `profile_summary.json`（各段占比）与 `trace.json`
  - 手册内容（每步给可直接粘贴的 bash，一律用 `$AUTOTAVERN_ROOT`，不写用户名/IP）：①拉分支、`pip install openskill pynvml` 到现有环境；②确认 Hugging Face 镜像或 BGE 缓存是否存在（spec §8 未决 2，只查不装）；③用 `artifact_sync` 把 `runs/*/checkpoints/*.pt`（S/L/rung1 全部）上传 VPS，并在本机 `pull_vps_data.py --what ckpt` 校验 sha256；④生成 R1-v0 库与曲线；⑤跑 small 20 轮试跑（`SEEDSET_SMOKE`），核对 `metrics.jsonl` 新键、`resources.jsonl`、`diagnose`、精简 checkpoint 上传；⑥对 S-200、L-575、L-600、rung1_v2-875 跑 `eval_suite --seedset accept`（R1 T0–T4 各 512 局、R2 network+lookahead、R3 四者 + 随机初始化基线 256 桌）；⑦跑 `profile_iter.py`；⑧把汇总 JSON 拷进 `results/stage2a_baselines/` 并提交
- [ ] **Step 1: 写失败测试**（profile 报告字段齐全）→ **Step 2** 失败 → **Step 3** 实现脚本与手册 → **Step 4** 通过
- [ ] **Step 5: 在 node01 按手册执行 ①–⑧**（Koro 执行命令，Antigravity/Claude 读回传数据）；核对 §2A 验收清单：R2 对 S-200/L-600 的 `network` 口径 `decision_accuracy` 与 `results/*/eval.json` 归档值一致（0.3739 / 0.3253，误差 0）
- [ ] **Step 6: 提交** `docs(runbook): Stage 2A node01 runbook, profiling script, baseline results`

---

## 收尾（全部任务完成后）
- [ ] `pytest -v` 全绿；隐私扫描（用户名、IP、`C:\Users`、`D:\` 等本机路径、令牌）为零
- [ ] Codex 红队复审：`git diff claude/stage2-design...agy/stage2a` 通过 stdin 交给 `codex exec -s read-only --ephemeral -`（默认 high），要求 `P0/P1/P2` + `GO / FIX-FIRST`；FIX-FIRST 项修完再审
- [ ] Claude 审阅后合并；更新 `docs/EXPERIMENT_LOG.md` 加入 2A 基线表（含样本量与置信区间）
- [ ] 进入 spec §5.6 的 Codex xhigh 科研设计轮（输入：2A 基线、剖析、资源数据）
