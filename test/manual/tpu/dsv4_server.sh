#!/usr/bin/env bash
# Serve the real DeepSeek-V4-Flash-FP8 checkpoint through launch_server.
#
# Weight load is ~7-17 min (page cache decides); the fp8 expert weights leave
# ~40 GB/rank resident at TP=8, so --mem-fraction-static 0.70 fits (the pool
# itself is unused -- the adapter keeps its own caches per request).
#
#   test/manual/tpu/dsv4_server.sh [port] [extra launch_server args...]
#
# Decode is batched across requests, so concurrency amortises instead of
# multiplying: eight pumped requests measured 1.77 s/token each, where running
# them one at a time costs 4.4 s. Prefill is still one request at a time
# (~1.3 s per 64 tokens), which is what TTFT pays under a burst.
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
  --mem-fraction-static 0.70 \
  --context-length 2048 \
  --max-running-requests 8 \
  --disable-radix-cache \
  --port "$PORT" \
  --watchdog-timeout 1200 \
  "$@"
