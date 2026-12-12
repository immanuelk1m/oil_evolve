#!/bin/bash
# Pruned 0f195409: same steps as run_node.sh. Re-running resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
D() { "$HOME/.local/bin/uv" run -q --no-project --with optuna==4.5.0 --with pandas --with numpy --with pyyaml python hpo/tune_pruned.py "$@"; }
V() { .venv/bin/python hpo/tune_pruned.py "$@"; }
echo "hpo 0f195409_prune start $(date)"
for step in setup check space; do echo "== $step $(date)"; V $step; done
echo "== tune $(date)"; D tune
for step in final report; do echo "== $step $(date)"; V $step; done
echo "hpo 0f195409_prune done $(date)"
