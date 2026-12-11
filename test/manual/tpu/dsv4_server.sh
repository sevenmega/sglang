#!/usr/bin/env bash
# Serve the real DeepSeek-V4-Flash-FP8 checkpoint through launch_server.
#
# Weight load is ~17 min; free memory is ~42 GB/rank at TP=8, so the KV pool
# needs --mem-fraction-static >= 0.62 (the pool itself is unused -- the adapter
# keeps HF DynamicCache per request).
#
#   test/manual/tpu/dsv4_server.sh [port] [extra launch_server args...]
#
# The adapter runs the body once per request per step, so keep
# --max-running-requests small: two concurrent requests double the decode cost.
set -euo pipefail

PORT=${1:-30077}
shift || true
REPO=/workspace/sglang
cd "$REPO" || exit 1

export USE_PPL=1
export SGLANG_EXTERNAL_MODEL_PACKAGE=dsv4_sgl
export PYTHONPATH="$REPO/test/manual/tpu:$PYTHONPATH"
# The schedulers spawn without torchrun, so tpudnn's C2C chip map needs this.
export LOCAL_WORLD_SIZE=${LOCAL_WORLD_SIZE:-8}

exec python -m sglang.launch_server \
  --model-path /data/models/DeepSeek-V4-Flash-FP8 \
  --tp 8 \
  --mem-fraction-static 0.65 \
  --context-length 2048 \
  --max-running-requests 2 \
  --disable-radix-cache \
  --port "$PORT" \
  --watchdog-timeout 1200 \
  "$@"
