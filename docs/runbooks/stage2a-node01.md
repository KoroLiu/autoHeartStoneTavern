# Stage 2A node01 操作手册（环境检查、回传、基线复评与耗时剖析）

> 适用阶段：Stage 2A（M1 到 M5），模拟器固定 `TavernGym` 37.0.2（`37.0.2.256589`）。
> 适用范围：所有命令均基于 `$AUTOTAVERN_ROOT` 编写，不含个人用户名、本机绝对路径、服务器 IP 或令牌。

## 前置约定与通用开头

node01 上每次新开 shell 都先执行以下通用开头（新登录 shell 不会自动设置 `AUTOTAVERN_ROOT`，直连 GitHub 会超时须经代理）：

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern"
git pull https://ghfast.top/https://github.com/KoroLiu/autoHeartStoneTavern main && git log --oneline -1
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"; export PYTHONPATH="$PWD/src"
```

运行守则（`configs/lab_guard.yaml` 与 `docs/HANDOFF.md` §4）：
- **用卡上限**：本用户最多同时占 4 张 GPU；启动前每 30 秒检查一次，连续两次均无外来进程才判定为空闲。
- **副任务调度**：评估与剖析一律通过 `scripts/run_side_worker.sh` 启动；多条副任务通过 `$AUTOTAVERN_ROOT/side_workers/.claims` 协调选卡，总卡数不会超过 4 张；遇外来进程占卡时发 `SIGTERM`（120 秒宽限），保存进度后退出并在空闲后自动断点续跑。
- **复用环境**：复用 `$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern`，不新建 conda 环境。
- **磁盘守卫**：`runs/` 上限 15 GB；精简 checkpoint 经 VPS sha256 校验上传后才允许本地清理。

---

## 步骤 ①：拉取最新 `main` 并补齐依赖

> 现状：M4 已安装 `openskill>=5`；此步骤幂等，重复执行只确认依赖齐备。

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern"
git pull https://ghfast.top/https://github.com/KoroLiu/autoHeartStoneTavern main && git log --oneline -1
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"; export PYTHONPATH="$PWD/src"

"$PY" -m pip install "openskill>=5" pynvml
"$PY" -c "import torch, taverngym, openskill; print('torch', torch.__version__, 'sim', taverngym.game_version())"
```

成功标志：
- `git log --oneline -1` 显示最新 `main` 提交；
- 输出 `torch ... sim 37.0.2.256589`，无 `ModuleNotFoundError`。

---

## 步骤 ②：确认 Hugging Face 镜像与 BGE 模型缓存（只查不装）

对应设计文档 §8 未决问题 2：Stage 2A 只核实环境现状，**不安装** `sentence_transformers` 或下载 BGE 权重（留到 Stage 2B 消融 4）。

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern"
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"; export PYTHONPATH="$PWD/src"

echo "HF_ENDPOINT=${HF_ENDPOINT:-<unset>} HF_HOME=${HF_HOME:-<unset>}"
"$PY" -c "
import importlib.util
for pkg in ('sentence_transformers', 'transformers', 'huggingface_hub'):
    print(pkg, 'installed' if importlib.util.find_spec(pkg) else 'MISSING')
"
for d in "${HF_HOME:-/nonexistent}" "$HOME/.cache/huggingface" /data/hf_cache /data/models; do
  if [[ -d "$d" ]]; then
    echo "=== scan $d ==="
    find "$d" -maxdepth 3 -iname "*bge*" 2>/dev/null || true
  fi
done
curl -IsS --max-time 5 -o /dev/null -w "hf-mirror HTTP %{http_code}\n" https://hf-mirror.com || echo "hf-mirror unreachable"
```

成功标志：打印 `HF_ENDPOINT`/`HF_HOME`、三个包的安装状态、已有目录中的 BGE 缓存路径（或无输出），以及 `hf-mirror.com` 的 HTTP 状态行；把结果记下供 2B 参考。

---

## 步骤 ③：旧 checkpoint 全量上传 VPS 并在本机校验 sha256

> 现状：M3 已完成旧 checkpoint 全量上传并核对 sha256。此命令幂等，VPS 上已有同 sha256 文件时自动跳过。

**node01 执行**：

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern"
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"; export PYTHONPATH="$PWD/src"

for run in paper18m_stage1 small_factored_v1 rung1_small_v1 rung1_small_v2; do
  ckpt_dir="$AUTOTAVERN_ROOT/runs/$run/checkpoints"
  if compgen -G "$ckpt_dir/*.pt" >/dev/null; then
    echo "=== uploading $run ==="
    "$PY" -m autotavern_rl.artifact_sync --run "$run" --category ckpt "$ckpt_dir"/*.pt
  else
    echo "=== skip $run (no .pt found) ==="
  fi
done
```

**本机（Windows PowerShell）校验**：

```powershell
# 首次在新终端里运行前，先设置本机数据根目录（不要写进仓库）
# $env:AUTOTAVERN_LOCAL_DATA_ROOT = "<LOCAL_DATA_ROOT>"
if (-not $env:AUTOTAVERN_LOCAL_DATA_ROOT) { throw "请先设置 AUTOTAVERN_LOCAL_DATA_ROOT 环境变量" }
foreach ($run in @("paper18m_stage1", "small_factored_v1", "rung1_small_v1", "rung1_small_v2")) {
    python scripts/pull_vps_data.py --run $run --what ckpt --out-dir "$env:AUTOTAVERN_LOCAL_DATA_ROOT\runs"
}
```

成功标志：
- node01 每个 `.pt` 输出 `OK <run>/ckpt/<file> sha256=...` 且汇总 `N/N uploaded`；
- 本机每条 `pull_vps_data.py` 返回退出码 0，显示 `failed=0`（已拉过且 sha256 一致的文件计入 `skipped`）。

---

## 步骤 ④：核对（或首次生成）R1-v0 对手库、相对阶梯曲线与 R3 留出参照池

> **重要**：M4 已在 node01 上生成 `$AUTOTAVERN_ROOT/data/r1v0/` 与 `$AUTOTAVERN_ROOT/data/r3_pool/`。**M5 正式复评必须直接复用现有文件，不要重新生成库**（否则库条目与采样结果会变化，导致前后结果不可比）。

**核对现有文件（M5 推荐只跑这一段，开评前先确认链接未断且库与曲线摘要一致）**：

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"

# 1) 逐个确认 R3 留出参照池的符号链接都指向可读非空的常规文件
for name in S-200 L-575 rung1_v2-875; do
  p="$AUTOTAVERN_ROOT/data/r3_pool/$name.pt"
  test -f "$p" && test -r "$p" && test -s "$p" || { echo "BROKEN R3 LINK: $p"; exit 1; }
  echo "OK R3 ref: $name.pt -> $(readlink -f "$p")"
done

# 2) 核对曲线文件与库文件的 SHA256 自洽，并与 M4 smoke 摘要比对（若存在）
"$PY" -c "
import hashlib, json
from pathlib import Path
root = Path('$AUTOTAVERN_ROOT')
r1 = root / 'data/r1v0'
curves_p = r1 / 'curves_sim_bot_relative.json'
curves = json.loads(curves_p.read_text(encoding='utf-8'))
assert curves.get('curve_source') == 'sim_bot_relative', curves.get('curve_source')
assert str(curves.get('sim_version', '')).startswith('37.0.2'), curves.get('sim_version')
recorded = curves.get('library_sha256') or {}
need_libs = {'r1v0_exam.jsonl.gz', 'r1v0_train.jsonl.gz'}
assert need_libs <= set(recorded), f'missing library digests: {sorted(need_libs - set(recorded))}'
for fname, want in sorted(recorded.items()):
    got = hashlib.sha256((r1 / fname).read_bytes()).hexdigest()
    assert got == want, f'{fname} sha256 mismatch: disk={got} vs curves={want}'
    print(f'OK {fname} sha256={got[:16]}...')
curves_sha = hashlib.sha256(curves_p.read_bytes()).hexdigest()
print(f'OK curves_sim_bot_relative.json sha256={curves_sha[:16]}...')
smoke_sum = root / 'runs/paper18m_stage1/evals/L-600_smoke/summary.json'
if smoke_sum.exists():
    cfg = json.loads(smoke_sum.read_text(encoding='utf-8')).get('config', {})
    exam_sha = hashlib.sha256((r1 / 'r1v0_exam.jsonl.gz').read_bytes()).hexdigest()
    assert cfg.get('library_sha256') == exam_sha, 'r1v0_exam changed since M4 smoke!'
    assert cfg.get('curves_sha256') == curves_sha, 'curves changed since M4 smoke!'
    print('OK matches M4 L-600_smoke library_sha256 and curves_sha256')
"
```

成功标志：三条 `OK R3 ref` 均解析到实际 `.pt` 文件；`r1v0_exam.jsonl.gz`、`r1v0_train.jsonl.gz` 与 `curves_sim_bot_relative.json` 内部 `library_sha256` 一致；若节点上保留有 M4 的 `L-600_smoke/summary.json`，则进一步确认与 M4 smoke 的 `library_sha256`/`curves_sha256` 完全一致。

<details>
<summary>仅在全新节点首次搭建时执行（node01 已有文件时跳过）</summary>

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern"
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"; export PYTHONPATH="$PWD/src"

# 1) 生成 R1-v0 库 + 相对阶梯曲线（2000 局 bots，T1～T4 = 基准 × 1.0 / 1.5 / 2.25 / 3.375）
"$PY" -m autotavern_rl.opponent_library --games 2000 --threads 16 \
  --out-dir "$AUTOTAVERN_ROOT/data/r1v0" \
  --emit-relative-curves "$AUTOTAVERN_ROOT/data/r1v0/curves_sim_bot_relative.json"

# 2) 建立 R3 留出参照池（文件名即排行榜中的版本名，永远不进训练池）
mkdir -p "$AUTOTAVERN_ROOT/data/r3_pool"
ln -sf "$AUTOTAVERN_ROOT/runs/small_factored_v1/checkpoints/ckpt_step_00000200.pt" "$AUTOTAVERN_ROOT/data/r3_pool/S-200.pt"
ln -sf "$AUTOTAVERN_ROOT/runs/paper18m_stage1/checkpoints/ckpt_step_00000575.pt" "$AUTOTAVERN_ROOT/data/r3_pool/L-575.pt"
ln -sf "$AUTOTAVERN_ROOT/runs/rung1_small_v2/checkpoints/ckpt_step_00000875.pt" "$AUTOTAVERN_ROOT/data/r3_pool/rung1_v2-875.pt"
```

</details>

---

## 步骤 ⑤：small 20 轮监控试跑（`SEEDSET_SMOKE`）

> 现状：M2 已在 node01 跑通 `stage2a_m2_smoke`。如需复跑或核查监控字段，执行下面命令。

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern"
git pull https://ghfast.top/https://github.com/KoroLiu/autoHeartStoneTavern main && git log --oneline -1
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"; export PYTHONPATH="$PWD/src"

# 如需重跑（2 卡，等待空闲后启动）
bash scripts/run_stage_tmux.sh stage2a_m2_smoke 2 \
  configs/model_small.yaml configs/ppo_stage2a_m2_smoke.yaml stage2a_m2_smoke --wait-idle
```

跑完后核对新监控字段与产物：

```bash
"$PY" -c "
import json
from pathlib import Path
run = Path('$AUTOTAVERN_ROOT/runs/stage2a_m2_smoke')
lines = [json.loads(l) for l in (run / 'metrics.jsonl').read_text().splitlines() if l.strip()]
last = lines[-1]
need = {'per_rank', 'kl_pre_step_max', 'kl_post_update', 'rejected_actions', 'filter_cap_hits',
        't_env_step', 't_obs_encode', 't_inference', 't_backward', 't_optimizer', 't_ddp_sync',
        'adv_by_type', 'cond_entropy_by_type', 'diag_turns', 'resources', 'value_calib'}
missing = sorted(need - set(last))
print('iters:', len(lines), 'missing keys:', missing)
print('resources.jsonl lines:', sum(1 for _ in open(run / 'resources.jsonl')))
print('slim ckpts:', sorted(p.name for p in (run / 'checkpoints').glob('slim_step_*.pt')))
"
```

成功标志：`iters: 20`、`missing keys: []`、`resources.jsonl` 行数大于 0，存在 `slim_step_00000010.pt` 与 `slim_step_00000020.pt` 且 `.uploaded` 已登记。

---

## 步骤 ⑥：正式规模基线复评（S-200、L-575、L-600、rung1_v2-875）

口径（`docs/HANDOFF.md` §6 与设计文档 §5.1）：
- 种子集：`--seedset accept`（`SEEDSET_ACCEPT = 30_000`，绝不与选模集交叉）。
- R1：`T0,T1,T2,T3,T4` 每档 512 局，`sample` + `greedy` 两种出牌方式，复用 `$AUTOTAVERN_ROOT/data/r1v0/`。
- R2：`network` + `lookahead`（完整 288 题，`lookahead` 256 次战斗预演）。
- R3：由 `L-600_accept` 带 `--r3-pool "$AUTOTAVERN_ROOT/data/r3_pool" --r3-tables 256` 一次性完成 4 个基线（`L-600_accept`、`S-200`、`L-575`、`rung1_v2-875`）的 256 桌同桌互打与 OpenSkill 排行，并直接产出对三名 `HELD_OUT` 留出参照的差值；其余三个基线只跑 R1 与 R2，避免重复跑不含 `L-600` 的 R3。
- 调度：4 个 `run_side_worker.sh` 各占 1 张卡（共 4 卡，满足上限），撞卡自动让出并在空闲后断点续跑，完成每个子项即 `--push-run` 上传 VPS。

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern"
git pull https://ghfast.top/https://github.com/KoroLiu/autoHeartStoneTavern main && git log --oneline -1
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"; export PYTHONPATH="$PWD/src"

LIB="$AUTOTAVERN_ROOT/data/r1v0/r1v0_exam.jsonl.gz"
CURVES="$AUTOTAVERN_ROOT/data/r1v0/curves_sim_bot_relative.json"
R3_POOL="$AUTOTAVERN_ROOT/data/r3_pool"
COMMON="--seedset accept --r1-tiers T0,T1,T2,T3,T4 --r1-games 512 --r2 network,lookahead --decoding sample,greedy --library $LIB --curves $CURVES --threads 16"

# 1) L-600（含 R1 + R2 + 四基线统一 R3 256 桌）
bash scripts/run_side_worker.sh eval_L600 1 \
  "$PY -m autotavern_rl.eval_suite --ckpt $AUTOTAVERN_ROOT/runs/paper18m_stage1/checkpoints/ckpt_step_00000600.pt --name L-600_accept --out $AUTOTAVERN_ROOT/runs/paper18m_stage1/evals $COMMON --r3-pool $R3_POOL --r3-tables 256 --push-run paper18m_stage1"

# 2) L-575（R1 + R2）
bash scripts/run_side_worker.sh eval_L575 1 \
  "$PY -m autotavern_rl.eval_suite --ckpt $AUTOTAVERN_ROOT/runs/paper18m_stage1/checkpoints/ckpt_step_00000575.pt --name L-575_accept --out $AUTOTAVERN_ROOT/runs/paper18m_stage1/evals $COMMON --push-run paper18m_stage1"

# 3) S-200（R1 + R2）
bash scripts/run_side_worker.sh eval_S200 1 \
  "$PY -m autotavern_rl.eval_suite --ckpt $AUTOTAVERN_ROOT/runs/small_factored_v1/checkpoints/ckpt_step_00000200.pt --name S-200_accept --out $AUTOTAVERN_ROOT/runs/small_factored_v1/evals $COMMON --push-run small_factored_v1"

# 4) rung1_v2-875（R1 + R2）
bash scripts/run_side_worker.sh eval_rung1v2 1 \
  "$PY -m autotavern_rl.eval_suite --ckpt $AUTOTAVERN_ROOT/runs/rung1_small_v2/checkpoints/ckpt_step_00000875.pt --name rung1_v2-875_accept --out $AUTOTAVERN_ROOT/runs/rung1_small_v2/evals $COMMON --push-run rung1_small_v2"
```

监控进度与检查完成状态：

```bash
tmux ls
for f in \
  "$AUTOTAVERN_ROOT/runs/paper18m_stage1/evals/L-600_accept/summary.json" \
  "$AUTOTAVERN_ROOT/runs/paper18m_stage1/evals/L-575_accept/summary.json" \
  "$AUTOTAVERN_ROOT/runs/small_factored_v1/evals/S-200_accept/summary.json" \
  "$AUTOTAVERN_ROOT/runs/rung1_small_v2/evals/rung1_v2-875_accept/summary.json"; do
  echo "=== $f ==="
  [[ -f "$f" ]] && "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print('status:', d.get('status'), 'done:', len(d.get('completed',[])), 'pending:', d.get('pending'))" "$f" || echo "not created yet"
done
```

成功标志：
- 4 个 `summary.json` 均为 `status: complete`、`pending: []`（`L-600_accept` 完成 13 个子项：10 个 R1 + 2 个 R2 + 1 个 R3；其余 3 个各完成 12 个子项）；
- 日志中每份结果上传打印 `[eval_suite] upload <name>__<file>: OK`；
- 每个副任务的 `$AUTOTAVERN_ROOT/side_workers/<session>/state.jsonl` 末行为 `{"state": "completed", "rc": 0}`。

---

## 步骤 ⑦：耗时剖析（small 与 18M，各跑 2 卡 DDP）

用与主线训练一致的 2 卡 DDP 配置跑 `scripts/profile_iter.py`（`--iters 3`，其中第 1 轮为热身，第 2 到 3 轮计入稳态分段占比；另加 1 轮受控 `torch.profiler` 捕获 `trace.json`）。`--push-run stage2a_profile` 自动把 `profile_summary.json` 传到 VPS 的 `stage2a_profile/diagnose/`。

> 注：如果步骤 ⑥ 的 4 个评估会话仍在运行，直接启动下方两个 2 卡副任务也安全，`lab_guard` 会自动排队等待直到总卡数不超过 4 张且有 2 张连续 30 秒空闲 GPU 再启动。

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern"
git pull https://ghfast.top/https://github.com/KoroLiu/autoHeartStoneTavern main && git log --oneline -1
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"; export PYTHONPATH="$PWD/src"

# 1) small 模型（2 卡 DDP）
bash scripts/run_side_worker.sh prof_small 2 \
  "$PY -m torch.distributed.run --standalone --nproc_per_node=2 scripts/profile_iter.py --model-cfg configs/model_small.yaml --train-cfg configs/ppo_mixed_small_verify.yaml --iters 3 --out $AUTOTAVERN_ROOT/runs/stage2a_profile/profile_small --push-run stage2a_profile"

# 2) paper 18M 模型（2 卡 DDP）
bash scripts/run_side_worker.sh prof_paper18m 2 \
  "$PY -m torch.distributed.run --standalone --nproc_per_node=2 scripts/profile_iter.py --model-cfg configs/model_paper.yaml --train-cfg configs/ppo_stage1_paper18m.yaml --iters 3 --out $AUTOTAVERN_ROOT/runs/stage2a_profile/profile_paper18m --push-run stage2a_profile"
```

查看剖析结论：

```bash
for d in profile_small profile_paper18m; do
  f="$AUTOTAVERN_ROOT/runs/stage2a_profile/$d/profile_summary.json"
  echo "=== $d ==="
  [[ -f "$f" ]] && "$PY" -c "import json,sys; s=json.load(open(sys.argv[1])); print(s['bottleneck']['summary']); print('fps:', round(s['decisions_per_sec'], 1), 'mean_iter_s:', round(s['mean_iter_s'], 2))" "$f" || echo "pending"
done
```

成功标志：
- `profile_small/` 与 `profile_paper18m/` 下均生成 `profile_summary.json` 和 `trace.json`；
- 日志打印 `[profile_iter] top=...` 及 `upload stage2a_profile/diagnose/<dir>__profile_summary.json: OK`；
- 明确看到 `rollout` 与 `update` 占比以及 8 段耗时（`env_step`、`obs_encode`、`inference`、`rollout_other`、`backward`、`optimizer`、`ddp_sync`、`update_other`；注：双卡下顶层 `segments` 为跨卡均值，各卡明细另存于 `per_rank`；DDP 梯度 all-reduce 重叠在 `backward` 内，`ddp_sync` 仅计显式控制与指标同步；GPU 算子明细见 `torch_profiler.top_cuda_ops` 与 `trace.json`）。

---

## 步骤 ⑧：本机拉取回传数据、核对 R2 零偏差并归档小汇总

**本机（Windows PowerShell）执行**：

```powershell
# 首次在新终端里运行前，先设置本机数据根目录（不要写进仓库）
# $env:AUTOTAVERN_LOCAL_DATA_ROOT = "<LOCAL_DATA_ROOT>"
if (-not $env:AUTOTAVERN_LOCAL_DATA_ROOT) { throw "请先设置 AUTOTAVERN_LOCAL_DATA_ROOT 环境变量" }
$env:PYTHONPATH = "$PWD\src"
foreach ($run in @("paper18m_stage1", "small_factored_v1", "rung1_small_v2")) {
    python scripts/pull_vps_data.py --run $run --what evals --out-dir "$env:AUTOTAVERN_LOCAL_DATA_ROOT\runs"
}
python scripts/pull_vps_data.py --run stage2a_profile --what diagnose --out-dir "$env:AUTOTAVERN_LOCAL_DATA_ROOT\runs"
```

**核对 Stage 2A 验收红线（S-200 与 L-600 的 R2 `network` `decision_accuracy` 误差为 0）**：

```powershell
if (-not $env:AUTOTAVERN_LOCAL_DATA_ROOT) { throw "请先设置 AUTOTAVERN_LOCAL_DATA_ROOT 环境变量" }
python -c "
import json, os
from pathlib import Path
root = Path(os.environ['AUTOTAVERN_LOCAL_DATA_ROOT']) / 'runs'
checks = [
    ('S-200', Path('results/small_factored_v1/eval.json'), root / 'small_factored_v1/evals/S-200_accept__r2_network.json'),
    ('L-600', Path('results/paper18m_stage1/eval.json'), root / 'paper18m_stage1/evals/L-600_accept__r2_network.json'),
]
for label, old_p, new_p in checks:
    old = json.loads(old_p.read_text())['tavernbench']['decision_accuracy']
    new = json.loads(new_p.read_text())['decision_accuracy']
    print(f'{label}: archived={old:.6f}, stage2a={new:.6f}, diff={abs(old - new):.2e}')
    assert abs(old - new) < 1e-9, f'{label} mismatch!'
print('R2 parity check PASSED')
"
```

**归档到 Git**：
- 只把小汇总 JSON（`summary.json`、`manifest.json`、`r1_*.json`、`r2_*.json`、`r3.json`、`profile_summary.json`）按 `results/stage2a_baselines/README.md` 的目录结构拷入 `results/stage2a_baselines/`；
- **严禁**提交 `*_games.jsonl`、`*_items.jsonl`、`*_tables.jsonl`、`trace.json` 或任何 `.pt` 权重进 Git；
- 由 Claude 读取回传数据，把带样本量与 95% 置信区间的基线表写入 `docs/EXPERIMENT_LOG.md`，然后进入设计文档 §5.6 的 Codex 科研设计轮。
