# Stage 2C Runbook (`node01`, 4 x RTX 4090)

Stage 2C upgrades the Stage 2B `2/4/2/0` seat mixer to the Spec §5.5 v2 **`2/2/1/3` adaptive calibrated library** regime:
- `2` learners (`fp32_eager`, strict `first_mb_ratio_max_err < 1e-4`)
- `2` PFSP historical snapshots (`wave_max_snapshots=2`, `snapshot_precision="bf16"`)
- `1` engine bot anchor
- `3` calibrated training library seats (`split="train"` strictly enforced, hidden player `stats` counters round-tripped, adaptive rung starting at `T2=2.0`, `±0.25` step on 2 consecutive `256`-table 95% CI windows outside `[3.5, 5.0]`)
- `grad_norm_clip=0.5` + late cosine LR decay (`7.5e-5 -> 3.0e-5` over iterations 400..800)

All paths below use `$AUTOTAVERN_ROOT` — never commit personal usernames, local absolute paths, server IPs, or tokens.

## 0. Pull Latest `main`

```bash
export AUTOTAVERN_ROOT="$HOME/autoHeartStoneTavern"
source "$AUTOTAVERN_ROOT/env_node01.sh"
cd "$AUTOTAVERN_ROOT/repos/autoHeartStoneTavern"
git pull https://ghfast.top/https://github.com/KoroLiu/autoHeartStoneTavern main && git log --oneline -1
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"; export PYTHONPATH="$PWD/src"
```

## 1. Build the Stage 2C (`R2C`) Calibrated Library

Combines 1,500 fresh engine-bot games (`include_stats=True`, seeds `7_500_000+`) with 500 strong Stage 2B Run 1 policy games (seeds `7_800_000+`, zero `HELD_OUT` checkpoints) while keeping `curves_sim_bot_relative.json` anchored to the R1-v0 engine-bot ruler:

```bash
"$PY" scripts/build_stage2c_library.py \
  --out-dir "$AUTOTAVERN_ROOT/data/r2c" \
  --bot-games 1500 \
  --policy-ckpts \
    "$AUTOTAVERN_ROOT/runs/stage2b_run1_paper18m/checkpoints/slim_step_00000400.pt" \
    "$AUTOTAVERN_ROOT/runs/stage2b_run1_paper18m/checkpoints/slim_step_00000600.pt" \
    "$AUTOTAVERN_ROOT/runs/stage2b_run1_paper18m/checkpoints/slim_step_00000800.pt" \
  --policy-games 500 \
  --reference-curves "$AUTOTAVERN_ROOT/data/r1v0/curves_sim_bot_relative.json" \
  --threads 16 \
  --device cuda:0
```

## 2. Pre-Flight Audit (`R2C` Acceptance Gate)

Verify `split_overlap_seeds == 0`, `stats_coverage == 1.0`, and improved T3/T4 diversity (`min_Neff` vs R1-v0):

```bash
mkdir -p "$AUTOTAVERN_ROOT/runs/stage2c_audit"
"$PY" scripts/audit_library.py \
  --library "$AUTOTAVERN_ROOT/data/r2c/r2c_exam.jsonl.gz" \
  --train-library "$AUTOTAVERN_ROOT/data/r2c/r2c_train.jsonl.gz" \
  --exam-library "$AUTOTAVERN_ROOT/data/r2c/r2c_exam.jsonl.gz" \
  --curves "$AUTOTAVERN_ROOT/data/r2c/curves_sim_bot_relative.json" \
  --out "$AUTOTAVERN_ROOT/runs/stage2c_audit/r2c_audit.json" \
  --sample-draws 1000 && \
"$PY" -m autotavern_rl.artifact_sync \
  --run stage2c_audit --category diagnose \
  "$AUTOTAVERN_ROOT/runs/stage2c_audit/r2c_audit.json"
```

## 3. Launch Stage 2C Run 1 (4 GPUs, Warm-Start from Stage 2B Run 1 Best Milestone)

Set `INIT_CKPT` to the best verified Stage 2B Run 1 slim checkpoint (e.g. `slim_step_00000800.pt` or `slim_step_00000650.pt`):

```bash
INIT_CKPT="$AUTOTAVERN_ROOT/runs/stage2b_run1_paper18m/checkpoints/slim_step_00000800.pt"
test -f "$INIT_CKPT" || { echo "MISSING INIT_CKPT: $INIT_CKPT"; exit 1; }

bash scripts/run_stage_tmux.sh stage2c_run1 4 \
  configs/model_paper.yaml \
  configs/ppo_stage2c_run1_paper18m.yaml \
  stage2c_run1_paper18m \
  --init-from "$INIT_CKPT" \
  --library "$AUTOTAVERN_ROOT/data/r2c/r2c_train.jsonl.gz" \
  --curves "$AUTOTAVERN_ROOT/data/r2c/curves_sim_bot_relative.json" \
  --wait-idle
```

> Resume safety: `ppo_train.py` persists `library_difficulty_state`, `library_sha256`, and `curves_sha256` inside every full checkpoint and broadcasts the exact rung state across all 4 DDP ranks at the end of every iteration. Re-run with `--resume --wait-idle` using the same `--library` and `--curves`.

## 4. Evaluate Stage 2C Milestones on Frozen `R1-v0` Exam Ruler (Apples-to-Apples)

Always evaluate Stage 2C checkpoints on the **frozen `r1v0_exam.jsonl.gz` + `L-575` (`HELD_OUT`)** suite so T1..T4, R2 TavernBench, and R3 OpenSkill remain strictly comparable against `L-600` and Stage 2B Run 1:

```bash
LIB="$AUTOTAVERN_ROOT/data/r1v0/r1v0_exam.jsonl.gz"
CURVES="$AUTOTAVERN_ROOT/data/r1v0/curves_sim_bot_relative.json"
R3_POOL="$AUTOTAVERN_ROOT/data/r3_pool"

for shard in 0 1 2 3; do
  bash scripts/run_side_worker.sh "eval_stage2c_s${shard}" 1 \
    "$PY -m autotavern_rl.eval_suite --watch $AUTOTAVERN_ROOT/runs/stage2c_run1_paper18m/checkpoints --every-slim --step-stride 50 --shard-total 4 --shard-index ${shard} --max-polls 1 --name stage2c --out $AUTOTAVERN_ROOT/runs/stage2c_run1_paper18m/evals --seedset select --r1-tiers T0,T1,T2,T3,T4 --r1-games 512 --r2 network --decoding sample,greedy --library $LIB --curves $CURVES --r3-pool $R3_POOL --r3-tables 256 --threads 8 --push-run stage2c_run1_paper18m"
done
```
