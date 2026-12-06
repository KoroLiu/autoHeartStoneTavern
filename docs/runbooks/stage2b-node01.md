# Stage 2B node01 操作手册（4 卡主线训练、副卡评估、对照消融与 2C 建库前置核查）

> 适用阶段：Stage 2B（B1 到 B3），模拟器固定 `TavernGym` 37.0.2（`37.0.2.256589`）。
> 适用范围：所有命令均基于 `$AUTOTAVERN_ROOT` 编写，不含个人用户名、本机绝对路径、服务器 IP 或令牌。

## 前置约定与通用开头

node01 上每次新开 shell 先执行通用开头（新登录 shell 不会自动设置 `AUTOTAVERN_ROOT`，直连 GitHub 会超时须经代理）：

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern"
git pull https://ghfast.top/https://github.com/KoroLiu/autoHeartStoneTavern main && git log --oneline -1
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"; export PYTHONPATH="$PWD/src"
```

运行守则（`configs/lab_guard.yaml` 与 `docs/HANDOFF.md` §4、§5）：
- **精度决策（已锁定）**：基于 B1 四格实测（`results/stage2b_b1/precision_bench.json`），Stage 2B 全部 18M 主线、对照与 small 消融均锁定 `precision: fp32`、`allow_tf32: false`、`compile: false`（`fp32_eager`）。
- **用卡上限与配比**：本用户最多同时占 4 张 GPU，启动前连续两次、间隔 30 秒确认无外来进程；18M 主线 Run 1 使用 **4 卡**（`n_games_per_rank=32`，每轮精确对齐 65,536 决策 = 8 个全局 8,192 minibatch，与 2 卡批大小语义严格一致）。主线占满 4 卡期间，副卡评估/消融会自动排队并在主线结束后启动；若需并发跑副任务，请改以 2 卡启动主线（`n_games_per_rank=32` 或 `64` 均保持全局 65,536 上限）。
- **副任务命令约束**：`scripts/run_side_worker.sh` 的 `"<命令>"` 禁写未引号包裹的 shell 操作符（多步命令须写脚本传 `"bash /tmp/xxx.sh"`），规则与机制见 `docs/HANDOFF.md` §5 第 11 条。
- **留出参照隔离**：`HELD_OUT = ("S-200", "L-575", "rung1_v2-875")` 严禁进入训练快照池或 2C 训练库。

---

## 已完成前置里程碑（B1 与 B2 归档参考）

### B1：零成本 R2 双读数与 18M 精度四格基准（已完成）
- 结果已归档至 `results/stage2b_b1/r2_dual_readout.json` 与 `results/stage2b_b1/precision_bench.json`（结论见 `docs/EXPERIMENT_LOG.md` §6）。
- 复现参考命令（无须重跑）：
  - R2 双读数：`"$PY" scripts/diagnose_r2.py --ckpts S-200=...,L-600=...,L-575=...,rung1_v2-875=... --out "$AUTOTAVERN_ROOT/runs/stage2b_b1/r2_dual"`
  - 18M 四格精度基准：`"$PY" -m torch.distributed.run --standalone --nproc_per_node=2 scripts/bench_precision.py --model-cfg configs/model_paper.yaml --train-cfg configs/ppo_stage1_paper18m.yaml --iters 30 --out "$AUTOTAVERN_ROOT/runs/stage2b_b1/precision_bench"`

### B2：4 卡 20 轮热启 + 2 轮 `--resume` 冒烟（已通过）
- 运行 `stage2b_b2_smoke`（4 卡 `fp32_eager`、`--init-from L-600`、`2/4/2/0` PFSP + KL Anchor + LR warmup，跑满 20 轮后自动 `--resume` 续跑 21 到 22 轮）全部指标过线：
  - 首轮首 minibatch 零更新校验 `kl_anchor_first_mb = 5.04e-09 < 1e-6`；
  - 全 22 轮 `max(first_mb_ratio_max_err) = 6.20e-06 < 1e-4`、0 NaN；
  - LR 1 到 10 轮线性爬坡 `1.50e-05 → 7.50e-05`；
  - PFSP 快照在 it10/it20 自动注册，`--resume` 后 21 到 22 轮无缝恢复对手池、优化器与 KL 参考策略；
  - 4 卡稳态吞吐均速 `20.6s/iter`（`11.59M aligned_learner_decisions/hr`）。

---

## 步骤 ①：2C 建库前置只读核查（`scripts/audit_library.py`）

只读检查现有 `$AUTOTAVERN_ROOT/data/r1v0/`（绝不修改已冻结的 `R1-v0` 文件），一次性盘点：① 玩家级隐藏 counter（`stats`、`counters`、`effects`、`trinkets`、`deity` 等）随注入往返的缺失与残留情况；② `train`/`exam` 来源桌 `source_seed` 零交集；③ T1 到 T4 × 第 1 到 15 回合实际抽样的唯一来源桌数、唯一条目数与有效唯一条目数 $N_{\mathrm{eff}} = 1/\sum p_i^2$。纯 CPU，耗时约 10 到 30 秒：

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern"
git pull https://ghfast.top/https://github.com/KoroLiu/autoHeartStoneTavern main && git log --oneline -1
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"; export PYTHONPATH="$PWD/src"

mkdir -p "$AUTOTAVERN_ROOT/runs/stage2b_audit"
AUDIT_RC=0
"$PY" scripts/audit_library.py \
  --library "$AUTOTAVERN_ROOT/data/r1v0/r1v0_exam.jsonl.gz" \
  --train-library "$AUTOTAVERN_ROOT/data/r1v0/r1v0_train.jsonl.gz" \
  --exam-library "$AUTOTAVERN_ROOT/data/r1v0/r1v0_exam.jsonl.gz" \
  --curves "$AUTOTAVERN_ROOT/data/r1v0/curves_sim_bot_relative.json" \
  --out "$AUTOTAVERN_ROOT/runs/stage2b_audit/r1v0_audit.json" \
  --sample-draws 1000 || AUDIT_RC=$?
if [[ -f "$AUTOTAVERN_ROOT/runs/stage2b_audit/r1v0_audit.json" ]]; then
  "$PY" -m autotavern_rl.artifact_sync --run stage2b_audit --category diagnose \
    "$AUTOTAVERN_ROOT/runs/stage2b_audit/r1v0_audit.json"
fi
if [[ "$AUDIT_RC" -ne 0 ]]; then
  echo "AUDIT FAILED (rc=$AUDIT_RC): inspect r1v0_audit.json before proceeding" >&2
  (exit "$AUDIT_RC")
else
  echo "AUDIT PASSED"
fi
```

成功标志：
- 输出 `split_overlap_seeds: 0`、隐藏字段清单及各档最小 $N_{\mathrm{eff}}$；
- 生成 `r1v0_audit.json` 并上传至 VPS `stage2b_audit/diagnose/`（输出 `OK`）。

---

## 步骤 ②：启动 Stage 2B Run 1 正式 4 卡 400 轮大训练（18M `fp32_eager`）

配置：`configs/model_paper.yaml` + `configs/ppo_stage2b_run1_paper18m.yaml`（`2/4/2/0` PFSP 池上限 12 + 每 50 轮注册、`kl_anchor` `β=0.03` it1 到 25 固定 / it26 到 100 线性退 0、LR warmup `1.5e-5 → 7.5e-5` 10 轮、每轮精确 65,536 对齐决策、`slim_every_iters=25` 自动上传 VPS）。4 卡预计约 2.8 到 3.3 小时跑完 400 轮：

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern"
git pull https://ghfast.top/https://github.com/KoroLiu/autoHeartStoneTavern main && git log --oneline -1
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"; export PYTHONPATH="$PWD/src"

INIT_CKPT="$AUTOTAVERN_ROOT/runs/paper18m_stage1/checkpoints/ckpt_step_00000600.pt"
test -f "$INIT_CKPT" || { echo "MISSING INIT_CKPT: $INIT_CKPT"; exit 1; }

bash scripts/run_stage_tmux.sh stage2b_run1 4 \
  configs/model_paper.yaml \
  configs/ppo_stage2b_run1_paper18m.yaml \
  stage2b_run1_paper18m \
  --init-from "$INIT_CKPT" \
  --wait-idle
```

观察与健康核查：

```bash
tmux ls
tail -n 30 "$AUTOTAVERN_ROOT/runs/stage2b_run1_paper18m/train.log"
```

成功标志：
- `train.log` 确认在 4 张空闲卡上启动，首轮 `kl_anchor_first_mb < 1e-6` 且 `first_mb_ratio_max_err < 1e-4`；
- 每 5 轮自动刷新 VPS 面板与 `metrics.jsonl`，每 25 轮生成并上传 `slim_step_XXXXXXXX.pt`；
- 400 轮结束时退出码为 0，收到完成通知。

> **无缝续跑至 800 轮（推荐 · 启用 2× 快照推理提速）**：已内置 `configs/ppo_stage2b_run1_paper18m_800.yaml`（learner 严格维持 `fp32_eager`，仅对冻结 PFSP 对手启用 `wave_max_snapshots: 2` + `snapshot_precision: "bf16"`，单卡每波从 8 到 12 个碎小前向收敛为 2 个大 batch 前向 + 单次 H2D/D2H 同步，实测快照推理提速约 `3.6×～4.4×`，400 到 800 轮预计约 2.8 到 3.2 小时）。在 node01 上使用相同 `run_name` 加 `--resume --wait-idle` 无缝衔接 `ckpt_step_00000400.pt`、PFSP 池与优化器状态：
>
> ```bash
> export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
> source "$AUTOTAVERN_ROOT/env_node01.sh"
> cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern" \
>   && git pull https://ghfast.top/https://github.com/KoroLiu/autoHeartStoneTavern main \
>   && git log --oneline -1 \
>   && test -f configs/ppo_stage2b_run1_paper18m_800.yaml \
>   && bash scripts/run_stage_tmux.sh stage2b_run1_800 4 \
>        configs/model_paper.yaml \
>        configs/ppo_stage2b_run1_paper18m_800.yaml \
>        stage2b_run1_paper18m \
>        --resume \
>        --wait-idle
> ```
>
> 续跑完成后，用下方步骤 ③ 的 **4 卡并行分片评估（推荐 `--step-stride 50` 覆盖 450 到 800 共 8 个里程碑，约 80 分钟完成全科 R1/R2/R3 体检）** 即可自动回传 VPS 看板。

---

## 步骤 ③：副卡异步评估（R1 / R2 / R3）

> 当 Run 1 占用全部 4 卡时，直接挂起下面 1 卡副任务也是安全的：`lab_guard` 会识别当前已占满 4 卡，在 Run 1 完成后自动接棒执行（或在 Run 1 使用 2 卡时立即并行跑）。Run 1 配置已将 `keep_slim: 16`（约 1.15 GB），确保 400 轮产出的全部 16 个精简权重在训练结束后仍留在本地目录，不会因清理漏评早期步数；若后续续跑到 800 到 1,600 轮需补评已被本地清理的更早步数，可先用 `scripts/pull_vps_data.py --run stage2b_run1_paper18m --what ckpt` 从 VPS 取回归档权重再以 `eval_suite --ckpt` 单点补评。评估均使用 `SEEDSET_SELECT`（`--seedset select`，用于 2B 选模与晋级判定，不碰 `accept`/`final`）。

**单卡顺序监视 Run 1 全部精简 checkpoint（`--watch --every-slim`）**：

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern"
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"; export PYTHONPATH="$PWD/src"

LIB="$AUTOTAVERN_ROOT/data/r1v0/r1v0_exam.jsonl.gz"
CURVES="$AUTOTAVERN_ROOT/data/r1v0/curves_sim_bot_relative.json"
R3_POOL="$AUTOTAVERN_ROOT/data/r3_pool"

bash scripts/run_side_worker.sh eval_run1_watch 1 \
  "$PY -m autotavern_rl.eval_suite --watch $AUTOTAVERN_ROOT/runs/stage2b_run1_paper18m/checkpoints --every-slim --name run1 --out $AUTOTAVERN_ROOT/runs/stage2b_run1_paper18m/evals --seedset select --r1-tiers T0,T1,T2,T3,T4 --r1-games 512 --r2 network --decoding sample,greedy --library $LIB --curves $CURVES --r3-pool $R3_POOL --r3-tables 256 --threads 16 --push-run stage2b_run1_paper18m"
```

**推荐（训练结束或 4 卡全空时）：4 卡并行分片评估（`--shard-total 4 --shard-index 0..3`）**

`eval_suite` 按步数自身确定性分配各 worker 负责的 checkpoint（带 `--step-stride 25` 时按 `((step // 25) - 1) % 4` 精确均分，目录增删旧权重不漂移；不带 stride 时按 `step` 稳定哈希分片），多 worker 间零竞争且与单卡 `summary.json` 配置完全兼容。按单卡实测约 10.6 小时线性推算，4 卡并行评估全量 16 个精简权重（`--step-stride 25`）预计缩短到 **约 2.6 小时**（若改 `--step-stride 50` 评 8 个权重，预计 **约 1.3 小时**；四卡并发共享 CPU 时用 `--threads 8` 避免线程争用）：

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern"
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"; export PYTHONPATH="$PWD/src"

LIB="$AUTOTAVERN_ROOT/data/r1v0/r1v0_exam.jsonl.gz"
CURVES="$AUTOTAVERN_ROOT/data/r1v0/curves_sim_bot_relative.json"
R3_POOL="$AUTOTAVERN_ROOT/data/r3_pool"

# 全量每 25 轮（--step-stride 25 保证 4 卡精确均分且增删旧权重不漂移；如需每 50 轮快速扫描改为 --step-stride 50）
for shard in 0 1 2 3; do
  bash scripts/run_side_worker.sh "eval_run1_s${shard}" 1 \
    "$PY -m autotavern_rl.eval_suite --watch $AUTOTAVERN_ROOT/runs/stage2b_run1_paper18m/checkpoints --every-slim --step-stride 25 --shard-total 4 --shard-index ${shard} --max-polls 1 --name run1 --out $AUTOTAVERN_ROOT/runs/stage2b_run1_paper18m/evals --seedset select --r1-tiers T0,T1,T2,T3,T4 --r1-games 512 --r2 network --decoding sample,greedy --library $LIB --curves $CURVES --r3-pool $R3_POOL --r3-tables 256 --threads 8 --push-run stage2b_run1_paper18m"
done
```

成功标志：
- `$AUTOTAVERN_ROOT/runs/stage2b_run1_paper18m/evals/run1_stepXXXXXXXX/summary.json` 显示 `status: complete`、`pending: []`；
- 日志打印 `[eval_suite] upload ...: OK`；VPS 看板 `/runs/stage2b_run1_paper18m.html` 与 `/runs/stage2b_run1_paper18m/evals.html` 自动出现 R1/R2/R3 轨迹曲线。

---

## 步骤 ④：18M 因果对照与 small 单变量消融（副卡排队，按 spec §5.5 `v2` 顺序）

> **注意**：`run_side_worker.sh` 一次只传一条单命令或脚本路径，严禁把多条命令用 `&&` 或 `;` 拼进 `"<命令>"`。下面 2 卡任务均可直接排队，`lab_guard` 自动守住 4 卡总上限。

### 4.1 small 消融：`base` vs `gae_lambda=1.0` vs `entropy_mode=type_only`（每组 2 种子 × 200 轮）

Seed 1（`seed=42`，直接使用仓库 YAML）：

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern"
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"; export PYTHONPATH="$PWD/src"

for tag in base lam1 type_ent; do
  bash scripts/run_side_worker.sh "abl_small_${tag}_s42" 2 \
    "$PY -m torch.distributed.run --standalone --nproc_per_node=2 -m autotavern_rl.ppo_train --model-cfg configs/model_small.yaml --train-cfg configs/ppo_stage2b_ablation_small_${tag}.yaml --run-dir $AUTOTAVERN_ROOT/runs/stage2b_abl_small_${tag}_s42 --resume"
done
```

Seed 2（`seed=1042`，用独立临时脚本生成 YAML 后启动，遵循无 shell 操作符规则）：

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern"
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"; export PYTHONPATH="$PWD/src"

mkdir -p /tmp/stage2b_s1042
for tag in base lam1 type_ent; do
  sed 's/^seed: 42$/seed: 1042/' "configs/ppo_stage2b_ablation_small_${tag}.yaml" > "/tmp/stage2b_s1042/${tag}.yaml"
  bash scripts/run_side_worker.sh "abl_small_${tag}_s1042" 2 \
    "$PY -m torch.distributed.run --standalone --nproc_per_node=2 -m autotavern_rl.ppo_train --model-cfg configs/model_small.yaml --train-cfg /tmp/stage2b_s1042/${tag}.yaml --run-dir $AUTOTAVERN_ROOT/runs/stage2b_abl_small_${tag}_s1042 --resume"
done
```

### 4.2 18M 因果对照（100 轮，与 Run 1 同为 4 卡 × `n_games_per_rank=32` = 128 桌/波：`4v4 + 同 Anchor` 与 `2/4/2 + 无 Anchor`）

> 为保证与 4 卡 Run 1 的严格单变量因果可比（相同并发桌数 128 桌/波、相同 PFSP 胜率窗更新节奏与相同每轮 65,536 对齐决策），两个 18M 对照均以 **4 卡** 排队运行（每组 100 轮约 35 分钟，在 Run 1 结束后由 `lab_guard` 自动顺序接棒）。

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern"
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"; export PYTHONPATH="$PWD/src"

INIT_CKPT="$AUTOTAVERN_ROOT/runs/paper18m_stage1/checkpoints/ckpt_step_00000600.pt"

bash scripts/run_side_worker.sh ctrl_4v4 4 \
  "$PY -m torch.distributed.run --standalone --nproc_per_node=4 -m autotavern_rl.ppo_train --model-cfg configs/model_paper.yaml --train-cfg configs/ppo_stage2b_ctrl_4v4_paper18m.yaml --run-dir $AUTOTAVERN_ROOT/runs/stage2b_ctrl_4v4_paper18m --init-from $INIT_CKPT --resume"

bash scripts/run_side_worker.sh ctrl_no_anchor 4 \
  "$PY -m torch.distributed.run --standalone --nproc_per_node=4 -m autotavern_rl.ppo_train --model-cfg configs/model_paper.yaml --train-cfg configs/ppo_stage2b_ctrl_no_anchor_paper18m.yaml --run-dir $AUTOTAVERN_ROOT/runs/stage2b_ctrl_no_anchor_paper18m --init-from $INIT_CKPT --resume"
```

> 说明：副任务里同时带 `--init-from` 与 `--resume` 是安全的——首次启动尚无断点时从 `INIT_CKPT` 热启，撞卡礼让后重拉起时已有断点则优先 `--resume` 无损续跑。

---

## 步骤 ⑤：本机拉取回传数据

**本机（Windows PowerShell）执行**：

```powershell
if (-not $env:AUTOTAVERN_LOCAL_DATA_ROOT) { throw "请先设置 AUTOTAVERN_LOCAL_DATA_ROOT 环境变量" }
python scripts/pull_vps_data.py --run stage2b_run1_paper18m --what metrics,manifest,evals,resources --out-dir "$env:AUTOTAVERN_LOCAL_DATA_ROOT\runs"
python scripts/pull_vps_data.py --run stage2b_audit --what diagnose --out-dir "$env:AUTOTAVERN_LOCAL_DATA_ROOT\runs"
```

成功标志：每条 `pull_vps_data.py` 输出 `failed: 0`；拉取完成后归档小汇总进 `results/` 并更新 `docs/EXPERIMENT_LOG.md`。
