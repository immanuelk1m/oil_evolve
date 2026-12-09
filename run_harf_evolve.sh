#!/usr/bin/env bash
# Launch CLI-only MLEvolve for Pure Zero-Shot Chronos-2 + Retrieval HARF (step-based, NO wall-clock timeout).
# Usage:
#   bash run_harf_evolve.sh           # Full 100-step run (no wall-clock limit)
#   bash run_harf_evolve.sh --smoke   # 5-step smoke run (parallel_search_num=1)
#   RESUME_FROM=runs/<run_dir> STEPS=50 bash run_harf_evolve.sh   # continue a run's tree for 50 more steps
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

PYTHON_BIN="${ROOT}/.venv/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
  echo "Error: Python venv not found at ${PYTHON_BIN}; create it with: uv sync (in ${ROOT})" >&2
  exit 1
fi

export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

MODE="${1:-full}"
if [ "$MODE" = "--smoke" ]; then
  STEPS=5
  INITIAL_DRAFTS=2
  PARALLEL=1
  EXP_NAME="harf_chronos2_smoke"
else
  STEPS="${STEPS:-100}"
  INITIAL_DRAFTS="${INITIAL_DRAFTS:-4}"
  PARALLEL="${PARALLEL:-4}"
  EXP_NAME="${EXP_NAME:-harf_chronos2_step100}"
fi

echo "================================================================="
echo " Starting MLEvolve HARF (Pure Zero-Shot Chronos-2 + Retrieval)"
echo " Mode           : ${MODE}"
echo " Steps          : ${STEPS} (wall-clock time limit: NONE)"
echo " Initial drafts : ${INITIAL_DRAFTS} (Draft #1 = verified baseline seed)"
echo " Parallel slots : ${PARALLEL}"
echo " Python         : ${PYTHON_BIN}"
echo "================================================================="

exec "$PYTHON_BIN" -u run.py \
  exp_name="${EXP_NAME}" \
  init_solution.path="${INIT_SOLUTION:-${ROOT}/harf_task/seed_harf_baseline.py}" \
  agent.steps="${STEPS}" \
  agent.initial_drafts="${INITIAL_DRAFTS}" \
  agent.search.parallel_search_num="${PARALLEL}" \
  ${RESUME_FROM:+resume_from="${RESUME_FROM}"}
