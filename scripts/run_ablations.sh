#!/usr/bin/env bash
set -euo pipefail
data=${1:?usage: run_ablations.sh DATA MODEL_CONFIG JUDGE_CONFIG OUTPUT_DIR ROUND_ID}
model=${2:?model configuration required}
judge=${3:?judge configuration required}
output=${4:?output directory required}
round=${5:?judge round identifier required}
: "${G2V_DATA_ROOT:?set G2V_DATA_ROOT}"
python -m graph2vision ablate --input "$data" --out "$output/inputs.jsonl" \
  --conditions full keep1 remove replace pad4 pad6 noimg
python generate_answers.py --data "$output/inputs.jsonl" --config "$model" --output "$output/answers.jsonl"
python generate_judgments.py --answers "$output/answers.jsonl" --data "$data" \
  --config "$judge" --round-id "$round" --output "$output/scores.jsonl"
python show_results.py --input "$output/scores.jsonl" --analysis ablations \
  --output "$output/summary.json" --markdown "$output/summary.md"
