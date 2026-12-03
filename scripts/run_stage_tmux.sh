#!/usr/bin/env bash
# Launch a fixed-GPU Rung 1 training stage inside a detached tmux session with full lab guards.
#
# Usage:
#   export AUTOTAVERN_ROOT=/data/$USER/autoHeartStoneTavern
#   bash scripts/run_stage_tmux.sh <session_name> <n_gpus> <model_cfg> <train_cfg> <run_name> [--resume]
set -euo pipefail
ulimit -c 0

if [[ $# -lt 5 ]]; then
  echo "Usage: $0 <session_name> <n_gpus> <model_cfg> <train_cfg> <run_name> [--resume]" >&2
  exit 1
fi
if [[ -z "${AUTOTAVERN_ROOT:-}" ]]; then
  echo "ERROR: Set AUTOTAVERN_ROOT first." >&2
  exit 1
fi

SESSION="$1"
N_GPUS="$2"
MODEL_CFG="$3"
TRAIN_CFG="$4"
RUN_NAME="$5"
shift 5

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$AUTOTAVERN_ROOT/env_node01.sh"
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"
RUN_DIR="$AUTOTAVERN_ROOT/runs/$RUN_NAME"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "ERROR: $ENV_FILE not found. Run scripts/setup_node01.sh first." >&2
  exit 1
fi

CMD_ARR=(
  "$PY" -m autotavern_rl.lab_guard
  --n-gpus "$N_GPUS"
  --model-cfg "$MODEL_CFG"
  --train-cfg "$TRAIN_CFG"
  --run-dir "$RUN_DIR"
  --guard-cfg configs/lab_guard.yaml
  "$@"
)

printf -v Q_ENV '%q' "$ENV_FILE"
printf -v Q_REPO '%q' "$REPO_DIR"
Q_CMD=""
for arg in "${CMD_ARR[@]}"; do
  printf -v q_arg '%q' "$arg"
  Q_CMD+=" $q_arg"
done

FULL_CMD="source $Q_ENV && cd $Q_REPO && exec$Q_CMD"
tmux new-session -d -s "$SESSION" bash -c "$FULL_CMD"
echo "Started tmux session '$SESSION'. Attach with: tmux attach -t $SESSION"
