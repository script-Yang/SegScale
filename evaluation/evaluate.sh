#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if (( $# < 3 )); then
    echo "Usage: bash evaluation/evaluate.sh MODEL MANIFEST OUTPUT_DIR [inference options]" >&2
    exit 2
fi

# Keep the positional arguments authoritative for both inference and scoring.
python -m evaluation.inference "${@:4}" --model "$1" --input "$2" --output "$3"
python -m evaluation.evaluate --input "$2" --predictions "$3/predictions.jsonl" --output "$3/metrics.json"
