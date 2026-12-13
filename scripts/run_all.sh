#!/usr/bin/env bash
# Run every experiment on every configured dataset, in one go, on this machine.
#
#   scripts/run_all.sh                       # all datasets
#   scripts/run_all.sh jinan matsim_kelheim_25pct   # only these
#   SMOKE=1 scripts/run_all.sh               # 5k paths, order 3, 32 BC sources
#
# Datasets are independent, so a failure in one does not stop the others; the
# exit status is non-zero if any dataset failed.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

DATASETS=("$@")
if [ ${#DATASETS[@]} -eq 0 ]; then
    mapfile -t DATASETS < <(hon-ans datasets | awk '{print $1}')
fi

EXTRA=()
RESULTS_DIR="results"
if [ "${SMOKE:-0}" = "1" ]; then
    EXTRA=(--max-paths 5000 --max-order 3 --bc-sources 32)
    RESULTS_DIR=".smoke/results"
fi

mkdir -p logs
failed=()
for dataset in "${DATASETS[@]}"; do
    echo "=== ${dataset} ==="
    if ! hon-ans run --dataset "$dataset" \
            --results-dir "$RESULTS_DIR" \
            --continue-on-error \
            "${EXTRA[@]}" 2>&1 | tee "logs/${dataset}.log"; then
        failed+=("$dataset")
    fi
done

hon-ans aggregate --results-dir "$RESULTS_DIR"

if [ ${#failed[@]} -gt 0 ]; then
    echo "failed datasets: ${failed[*]}" >&2
    exit 1
fi
