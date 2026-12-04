#!/usr/bin/env bash
set -euo pipefail
name=${1:?usage: train_seeds.sh NAME MODEL_DIR TRAIN VALID OUTPUT_DIR [UPSTREAM_REPO]}
model=${2:?model directory required}
train=${3:?train JSONL required}
valid=${4:?validation JSONL required}
output=${5:?output directory required}
extra=()
if [[ -n ${6:-} ]]; then extra+=(--local-repo "$6"); fi
# Print commands by default. Set EXECUTE=1 to explicitly launch the three training runs.
if [[ ${EXECUTE:-0} == 1 ]]; then extra+=(--execute); fi
for seed in 42 43 44; do
  python -m graph2vision train-plan --name "$name" --model-path "$model" \
    --train "$train" --valid "$valid" --out "$output/seed$seed" --seed "$seed" "${extra[@]}"
done
