#!/usr/bin/env bash
set -euo pipefail
model=${1:?usage: serve_vllm.sh MODEL_PATH SERVED_NAME PORT}
served_name=${2:?served model name required}
port=${3:?port required}
# Select a vLLM environment that supports this model; no installation or downloads here.
# Endpoint binding is local by default. Configure remote access explicitly if needed.
exec vllm serve "$model" --served-model-name "$served_name" \
  --host "${VLLM_HOST:-localhost}" --port "$port" \
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE:-1}" \
  --max-model-len "${MAX_MODEL_LEN:-32768}" --limit-mm-per-prompt '{"image":8}'
