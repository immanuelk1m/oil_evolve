#!/usr/bin/env bash
# Start or resume independent Phase 5 comparison studies on the two-A5000 host.
set -euo pipefail
cd -- "$(dirname -- "$0")"
out="$HOME/myoil/harf/out/nested_oos"
mkdir -p "$out"
exec 9>"$out/launcher.lock"
flock -n 9 || { echo 'Nested comparison launcher is already running' >&2; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python - <<'PY'
from hpo.nested_comparison import MODELS, OUT, Comparison
for model in MODELS:
    if not (OUT / model / 'status.json').exists():
        Comparison(model).status('queued', '실행 대기')
PY

lane() {
    local cores=$1 gpu=$2 model failed=0
    shift 2
    for model in "$@"; do
        echo "$(date -Is) start $model"
        if nice -n 10 taskset -c "$cores" .venv/bin/python -u -m hpo.nested_comparison "$model" \
            --slots 2 --first-gpu "$gpu" >>"$out/$model/driver.log" 2>&1; then
            echo "$(date -Is) done $model"
        else
            echo "$(date -Is) failed $model: $out/$model/driver.log" >&2
            failed=1
        fi
    done
    return "$failed"
}
# Each completed study verifies its identity and seal before skipping all training.
lane 20-23 0 Naive AutoETS AutoARIMA & cpu=$!
lane 0-5 0 GRU & gru=$!
lane 6-11 1 iTransformer & itrans=$!
lane 12-15 0 TimeXer & timexer=$!
lane 16-19 1 HARF_252ba364 HARF_252ba364_slim HARF_36e40d65 & harf=$!
failed=0
for pid in "$cpu" "$gru" "$itrans" "$timexer" "$harf"; do
    wait "$pid" || failed=1
done
exit "$failed"
