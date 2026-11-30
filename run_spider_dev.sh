#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

# Explicit run configuration; edit these values for each experiment.
export OPENAI_API_BASE="${OPENAI_API_BASE:-http://127.0.0.1:8000/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-EMPTY}"  # Local endpoint; do not store real API keys here.
# export MODEL_NAME="Ministral-3-14B-Reasoning-2512"
# export MODEL_NAME="Qwen2.5-Coder-7B-Instruct"
export MODEL_NAME="${MODEL_NAME:-Qwen3.6-35B-A3B}"
export MAX_TOKENS="${MAX_TOKENS:-16384}"
export TEMPERATURE="${TEMPERATURE:-0}"

DATA_ROOT="${DATA_ROOT:-${SCRIPT_DIR}/../datasets/spider}"
RUN_ID="${RUN_ID:-01}"
RUN_TAG="${RUN_TAG:-temp${TEMPERATURE}_run${RUN_ID#run}}"
MODEL_TAG="${MODEL_NAME//\//_}"
RUN_NAME="magsql_spider_dev_${MODEL_TAG}_${RUN_TAG}"
OUTPUT_DIR="${OUTPUT_DIR:-${SCRIPT_DIR}/outputs/${RUN_NAME}}"
WORKERS="${WORKERS:-16}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-600}"
PYTHON="${PYTHON:-python}"

printf 'Model: %s\nRun ID: %s\nRun tag: %s\nConfigured output: %s\n' "${MODEL_NAME}" "${RUN_ID}" "${RUN_TAG}" "${OUTPUT_DIR}"

exec "${PYTHON}" "${SCRIPT_DIR}/run_bird_dev.py" \
    --dataset spider \
    --data_root "${DATA_ROOT}" \
    --output_dir "${OUTPUT_DIR}" \
    --max_tokens "${MAX_TOKENS}" \
    --workers "${WORKERS}" \
    --request_timeout "${REQUEST_TIMEOUT}" \
    "$@"
