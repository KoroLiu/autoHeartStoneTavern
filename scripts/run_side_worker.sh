#!/usr/bin/env bash
# Launch a preemptible side worker (eval / ablation / library builder) inside a detached tmux session.
# lab_guard waits for idle GPUs (30 s double check, <= max_gpus_total incl. this user's main training),
# runs the command, yields to foreign processes (SIGTERM, 120 s grace) and relaunches it when idle again.
# Output goes to a persistent log; state transitions go to a JSON-lines state file.
#
# Usage:
#   export AUTOTAVERN_ROOT=$HOME/autoHeartStoneTavern
#   bash scripts/run_side_worker.sh <session_name> <n_gpus> "<command>" [extra lab_guard args]
#   Note: "<command>" runs via shlex.split + Popen(shell=False); put multi-step commands in a script ("bash /tmp/job.sh").
# Example:
#   bash scripts/run_side_worker.sh side_eval 1 "python -m autotavern_rl.eval_suite --watch runs/my_run"
set -euo pipefail
ulimit -c 0

if [[ $# -lt 3 ]]; then
  echo "Usage: $0 <session_name> <n_gpus> \"<command>\" [extra lab_guard args]" >&2
  exit 1
fi
if [[ -z "${AUTOTAVERN_ROOT:-}" ]]; then
  echo "ERROR: Set AUTOTAVERN_ROOT first." >&2
  exit 1
fi

SESSION="$1"
N_GPUS="$2"
SIDE_CMD="$3"
shift 3

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="$AUTOTAVERN_ROOT/env_node01.sh"
PY="$AUTOTAVERN_ROOT/envs/autoHeartStoneTavern/bin/python"
WORK_DIR="$AUTOTAVERN_ROOT/side_workers/$SESSION"
LOG_FILE="$WORK_DIR/side_worker.log"
STATE_FILE="$WORK_DIR/state.jsonl"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "ERROR: $ENV_FILE not found. Run scripts/setup_node01.sh first." >&2
  exit 1
fi

mkdir -p "$WORK_DIR"

CMD_ARR=(
  "$PY" -m autotavern_rl.lab_guard
  --side-worker
  --worker-name "$SESSION"
  --n-gpus "$N_GPUS"
  --cmd "$SIDE_CMD"
  --state-file "$STATE_FILE"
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
FULL_CMD="set -o pipefail; source $Q_ENV && cd $Q_REPO && export PYTHONUNBUFFERED=1 && echo \"[run_side_worker] Started session $Q_SESSION at \$(date -Is)\" | tee -a $Q_LOG && $Q_CMD 2>&1 | tee -a $Q_LOG; RC=\${PIPESTATUS[0]}; echo \"[run_side_worker] Exited session $Q_SESSION at \$(date -Is) with code \$RC\" | tee -a $Q_LOG; exit \$RC"
tmux new-session -d -s "$SESSION" bash -c "$FULL_CMD"
echo "Started tmux session '$SESSION' (log: $LOG_FILE, state: $STATE_FILE). Attach with: tmux attach -t $SESSION"
