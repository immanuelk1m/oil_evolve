#!/bin/bash
# Tune the evolve best on pre-2023 validation origins, evaluate once on 168 origins. Re-running resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
D() { "$HOME/.local/bin/uv" run -q --no-project --with optuna==4.5.0 --with pandas --with numpy --with pyyaml python hpo/tune_solution.py "$@"; }
echo "hpo start $(date)"
V() { .venv/bin/python hpo/tune_solution.py "$@"; }
for step in setup check space; do echo "== $step $(date)"; V $step; done
echo "== tune $(date)"; D tune
for step in final report; do echo "== $step $(date)"; V $step; done
echo "hpo done $(date)"
