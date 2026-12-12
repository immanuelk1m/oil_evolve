#!/bin/bash
# Simplified node 252ba364: tune constants on pre-2023 origins, evaluate once. Re-running resumes.

set -euo pipefail
cd "$(dirname "$0")/.."
HPO_NODE=252ba364_slim
D() { "$HOME/.local/bin/uv" run -q --no-project --with optuna==4.5.0 --with pandas --with numpy --with pyyaml python hpo/tune_252ba364_slim.py "$@"; }
V() { .venv/bin/python hpo/tune_252ba364_slim.py "$@"; }
echo "hpo $HPO_NODE start $(date)"
for step in setup check space; do echo "== $step $(date)"; V $step; done
echo "== tune $(date)"; D tune
for step in final report; do echo "== $step $(date)"; V $step; done
echo "hpo $HPO_NODE done $(date)"
