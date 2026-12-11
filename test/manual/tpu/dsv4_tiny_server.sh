#!/usr/bin/env bash
# Serve the two-layer random-weight DSV4 adapter through launch_server.
#
# The offline sgl.Engine path decodes correctly with the real checkpoint, but a
# /generate request against the HTTP server dies in process_batch_result_decode
# with IndexError. This brings the identical serving path up in ~1 min instead
# of the 17 min checkpoint load, so the bug can be iterated on.
#
#   test/manual/tpu/dsv4_tiny_server.sh [port]
#
# Then:
#   curl -s localhost:PORT/generate -H 'content-type: application/json' \
#     -d '{"input_ids": [[1,7,42,100,3]], "sampling_params": {"max_new_tokens": 4, "temperature": 0}}'
set -euo pipefail

PORT=${1:-30078}
REPO=/workspace/sglang
cd "$REPO" || exit 1

export USE_PPL=1
export DSV4_SGL_TINY=1
export DSV4_SGL_TRACE=${DSV4_SGL_TRACE:-1}
export SGLANG_EXTERNAL_MODEL_PACKAGE=dsv4_sgl
export PYTHONPATH="$REPO/test/manual/tpu:$PYTHONPATH"
# The schedulers spawn without torchrun, so tpudnn's C2C chip map needs this.
export LOCAL_WORLD_SIZE=${LOCAL_WORLD_SIZE:-8}

exec python -m sglang.launch_server \
  --model-path /tmp/dsv4tiny \
  --tp 8 \
  --mem-fraction-static 0.02 \
  --disable-radix-cache \
  --disable-overlap-schedule \
  --skip-tokenizer-init \
  --context-length 2048 \
  --port "$PORT" \
  --watchdog-timeout 600
