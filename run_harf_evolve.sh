#!/usr/bin/env bash
# Launch the fair HARF pipeline (pipeline.py): MLEvolve search on val52 -> automated HPO -> sealed evaluation ->
# leaderboard. Pure Zero-Shot Chronos-2 + Retrieval, step-based, NO wall-clock timeout.
# Usage:
#   bash run_harf_evolve.sh           # Full 100-step search + HPO + sealed evaluation (no wall-clock limit)
#   bash run_harf_evolve.sh --smoke   # 5-step smoke search (parallel_search_num=1; the sealed evaluation stays sealed)
#   RESUME_RUN=runs/<run_dir> bash run_harf_evolve.sh   # continue a stopped run from the stage it stopped at
#   RESUME_FROM=runs/<run_dir> STEPS=50 bash run_harf_evolve.sh   # continue a run's tree for 50 more steps
#   LLM_MODE=claude bash run_harf_evolve.sh   # Claude-only routing (config/modes/claude.yaml)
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

if [ -n "${RESUME_RUN:-}" ]; then   # the run keeps the settings it was started with
  exec "$PYTHON_BIN" -u pipeline.py resume_run="${RESUME_RUN}" "$@"
fi

MODE="${1:-full}"
POST_STAGES=True
if [ "$MODE" = "--smoke" ]; then
  STEPS=5
  INITIAL_DRAFTS=2
  PARALLEL=1
  EXP_NAME="harf_chronos2_smoke"
  POST_STAGES=False
else
  STEPS="${STEPS:-100}"
  INITIAL_DRAFTS="${INITIAL_DRAFTS:-1}"
  PARALLEL="${PARALLEL:-4}"
  EXP_NAME="${EXP_NAME:-harf_chronos2_step100}"
fi

echo "================================================================="
echo " Starting MLEvolve HARF (Pure Zero-Shot Chronos-2 + Retrieval)"
echo " Mode           : ${MODE}"
echo " Steps          : ${STEPS} (wall-clock time limit: NONE)"
echo " Initial drafts : ${INITIAL_DRAFTS} (Draft #1 = init_solution seed from config)"
echo " Parallel slots : ${PARALLEL}"
echo " Post stages    : ${POST_STAGES} (HPO -> sealed evaluation -> leaderboard)"
echo " LLM mode       : ${LLM_MODE:-mixed}"
echo " Python         : ${PYTHON_BIN}"
echo "================================================================="

exec "$PYTHON_BIN" -u pipeline.py \
  exp_name="${EXP_NAME}" \
  ${INIT_SOLUTION:+init_solution.path="${INIT_SOLUTION}"} \
  agent.steps="${STEPS}" \
  agent.initial_drafts="${INITIAL_DRAFTS}" \
  agent.search.parallel_search_num="${PARALLEL}" \
  llm_mode="${LLM_MODE:-mixed}" \
  pipeline.auto_run_post_stages="${POST_STAGES}" \
  ${RESUME_FROM:+resume_from="${RESUME_FROM}"}
