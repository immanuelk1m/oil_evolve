#!/usr/bin/env bash
# Run the fair HARF pipeline (run_harf_evolve.sh) inside a persistent tmux session.
# Usage:
#   bash run_harf_tmux.sh [SESSION_NAME] [--smoke]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
SESSION_NAME="${1:-harf_evolve}"
EXTRA_ARG="${2:-}"

mkdir -p "${ROOT}/runs"
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="${ROOT}/runs/tmux_${SESSION_NAME}_${STAMP}.log"

if tmux has-session -t "${SESSION_NAME}" 2>/dev/null; then
  echo "tmux session '${SESSION_NAME}' already exists."
  echo "Attach with: tmux attach -t ${SESSION_NAME}"
  echo "Or kill first: tmux kill-session -t ${SESSION_NAME}"
  exit 1
fi

CMD="cd '${ROOT}' && STEPS='${STEPS:-}' PARALLEL='${PARALLEL:-}' INITIAL_DRAFTS='${INITIAL_DRAFTS:-}' EXP_NAME='${EXP_NAME:-}' INIT_SOLUTION='${INIT_SOLUTION:-}' RESUME_FROM='${RESUME_FROM:-}' RESUME_RUN='${RESUME_RUN:-}' LLM_MODE='${LLM_MODE:-}' bash '${ROOT}/run_harf_evolve.sh' ${EXTRA_ARG} 2>&1 | tee -a '${LOG_FILE}'; echo '=== MLEvolve exited (rc='\$?') ===' | tee -a '${LOG_FILE}'; exec bash"

tmux new-session -d -s "${SESSION_NAME}" "${CMD}"
echo "Launched tmux session: ${SESSION_NAME}"
echo "Log file             : ${LOG_FILE}"
echo "Attach command       : tmux attach -t ${SESSION_NAME}"
