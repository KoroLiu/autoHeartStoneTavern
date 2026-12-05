#!/usr/bin/env bash
# Launch a fixed-GPU Rung 1 training stage inside a detached tmux session with full lab guards
# and persistent train.log capture (survives tmux exit/crashes).
#
# Usage:
#   export AUTOTAVERN_ROOT=$HOME/autoHeartStoneTavern
#   bash scripts/run_stage_tmux.sh <session_name> <n_gpus> <model_cfg> <train_cfg> <run_name> [--init-from <ckpt>] [--resume] [--wait-idle]
set -euo pipefail
ulimit -c 0

if [[ $# -lt 5 ]]; then
  echo "Usage: $0 <session_name> <n_gpus> <model_cfg> <train_cfg> <run_name> [--init-from <ckpt>] [--resume] [--wait-idle]" >&2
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
LOG_FILE="$RUN_DIR/train.log"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "ERROR: $ENV_FILE not found. Run scripts/setup_node01.sh first." >&2
  exit 1
fi

mkdir -p "$RUN_DIR"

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
printf -v Q_LOG '%q' "$LOG_FILE"
Q_CMD=""
for arg in "${CMD_ARR[@]}"; do
  printf -v q_arg '%q' "$arg"
  Q_CMD+=" $q_arg"
done

printf -v Q_SESSION '%q' "$SESSION"
FULL_CMD="set -o pipefail; source $Q_ENV && cd $Q_REPO && export PYTHONUNBUFFERED=1 && echo \"[run_stage_tmux] Started session $Q_SESSION at \$(date -Is)\" | tee -a $Q_LOG && $Q_CMD 2>&1 | tee -a $Q_LOG; RC=\${PIPESTATUS[0]}; echo \"[run_stage_tmux] Exited session $Q_SESSION at \$(date -Is) with code \$RC\" | tee -a $Q_LOG; exit \$RC"
tmux new-session -d -s "$SESSION" bash -c "$FULL_CMD"
echo "Started tmux session '$SESSION' (log: $LOG_FILE). Attach with: tmux attach -t $SESSION"
