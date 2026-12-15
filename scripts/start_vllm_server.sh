#!/usr/bin/env bash
# Launch an OpenAI-compatible vLLM server for ArguScore on a dedicated GPU server.
# Usage:
#   MODEL_ID="Qwen/Qwen2.5-7B-Instruct" PORT=8000 ./scripts/start_vllm_server.sh
#   MODEL_ID="Qwen/Qwen2.5-3B-Instruct" LORA_PATH="./adapter" ./scripts/start_vllm_server.sh

set -euo pipefail

MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.88}"
QUANTIZATION="${QUANTIZATION:-}"
LORA_PATH="${LORA_PATH:-}"
LORA_NAME="${LORA_NAME:-arguescore-lora}"

ARGS=(
  --model "${MODEL_ID}"
  --host "${HOST}"
  --port "${PORT}"
  --max-model-len "${MAX_MODEL_LEN}"
  --gpu-memory-utilization "${GPU_MEM_UTIL}"
)

if [[ -n "${QUANTIZATION}" ]]; then
  ARGS+=(--quantization "${QUANTIZATION}")
fi

if [[ -n "${LORA_PATH}" ]]; then
  ARGS+=(--enable-lora --lora-modules "${LORA_NAME}=${LORA_PATH}")
fi

echo "Starting vLLM OpenAI server: model=${MODEL_ID} port=${PORT}"
exec python -m vllm.entrypoints.openai.api_server "${ARGS[@]}"
