#!/bin/bash
# Node prone14: same steps as run_node.sh. Re-running resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
D() { "$HOME/.local/bin/uv" run -q --no-project --with optuna==4.5.0 --with pandas --with numpy --with pyyaml python hpo/tune_prone14.py "$@"; }
V() { .venv/bin/python hpo/tune_prone14.py "$@"; }
echo "hpo prone14 start $(date)"
for step in setup check space; do echo "== $step $(date)"; V $step; done
echo "== tune $(date)"; D tune
for step in final report; do echo "== $step $(date)"; V $step; done
echo "hpo prone14 done $(date)"
