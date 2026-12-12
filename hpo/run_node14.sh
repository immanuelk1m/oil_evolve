#!/bin/bash
# One 14-variable evolve node: tune constants on pre-2023 validation origins, evaluate once on 168 origins. Re-running resumes.
# usage: hpo/run_node14.sh <first 8 hex of node id>
set -euo pipefail
cd "$(dirname "$0")/.."
export HPO_NODE="$1"
D() { "$HOME/.local/bin/uv" run -q --no-project --with optuna==4.5.0 --with pandas --with numpy --with pyyaml python hpo/tune_node14.py "$@"; }
V() { .venv/bin/python hpo/tune_node14.py "$@"; }
echo "hpo $HPO_NODE start $(date)"
for step in setup check space; do echo "== $step $(date)"; V $step; done
echo "== tune $(date)"; D tune
for step in final report; do echo "== $step $(date)"; V $step; done
echo "hpo $HPO_NODE done $(date)"
