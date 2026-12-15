"""Uninstrumented split of one DSV4 decoder layer at batch 8.

`bench_batch_layer.py` reports sections through `patches._mark`, which
synchronizes at every boundary; that costs ~1.9x on the layer (30.9 ms
instrumented vs 15.9 ms not) and shifts the attribution to whichever section
drains first. This times each part on its own with a single sync per block, so
the numbers are additive and comparable to the e2e figure.

A layer's e2e here has no `all_reduce` (single process), so it is lower than
the same layer under TP=8.

    USE_PPL=1 python3 unittest/bench_comp_split.py [layer]
"""

import sys
import time

import torch
import torch_tpu  # noqa: F401
from transformers.cache_utils import DynamicCache

sys.path.insert(0, "/workspace/sglang/test/manual/tpu")
import dsv4_tpu.patches as patches  # noqa: E402
import dsv4_tpu.tp as tp  # noqa: E402
from dsv4_tpu import checkpoint, loader  # noqa: E402
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf  # noqa: E402
from transformers.models.deepseek_v4.configuration_deepseek_v4 import (  # noqa: E402
    DeepseekV4Config,
)

CKPT = "/data/models/DeepSeek-V4-Flash-FP8"
DEV = "tpu:0"
BATCH = 8
PROMPT = 64
LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12


def _time(fn, iters=4):
    for _ in range(2):
        fn()
    torch.tpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.tpu.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def main():
    patches.apply()
    tp.apply()
    cfg = DeepseekV4Config.from_pretrained(CKPT)
    cfg._attn_implementation_internal = "eager"
    ck = checkpoint.Checkpoint(CKPT)
    rotary = hf.DeepseekV4RotaryEmbedding(cfg).eval()
    layer = hf.DeepseekV4DecoderLayer(cfg, LAYER).eval().to(torch.bfloat16)
    tp.load_layer(ck, layer, LAYER, cfg, 0, 8)
    tp.shard_layer(layer, cfg, 0, 8)
    loader.upload(layer, DEV)

    def pos_pe(n, past):
        pid = torch.full((1, n), past, dtype=torch.long) + torch.arange(n).unsqueeze(0)
        pid = patches._stage(pid, DEV)
        return pid, {k: rotary(torch.zeros(1, n, cfg.hidden_size, dtype=torch.bfloat16).to(DEV),
                               position_ids=pid, layer_type=k)
                     for k in ("main", "compress")}

    caches = [DynamicCache(config=cfg) for _ in range(BATCH)]
    for c in caches:
        pid, pe = pos_pe(PROMPT, 0)
        x = patches._stage(torch.randn(1, PROMPT, cfg.hc_mult, cfg.hidden_size,
                                       dtype=torch.bfloat16), DEV)
        layer(x, input_ids=torch.zeros(1, PROMPT, dtype=torch.int64, device=DEV),
              position_embeddings=pe, position_ids=pid, attention_mask=None,
              past_key_values=c)
    torch.tpu.synchronize()

    def inputs(past):
        pid, pe = pos_pe(1, past)
        xs = patches._stage(torch.randn(BATCH, 1, cfg.hc_mult, cfg.hidden_size,
                                        dtype=torch.bfloat16), DEV)
        ids = torch.zeros(BATCH, 1, dtype=torch.int64, device=DEV)
        pidev = patches._stage(torch.full((BATCH, 1), past, dtype=torch.long), DEV)
        peb = {k: rotary(torch.zeros(BATCH, 1, cfg.hidden_size, dtype=torch.bfloat16).to(DEV),
                         position_ids=pidev, layer_type=k) for k in ("main", "compress")}
        return xs, ids, peb, pidev

    xs, ids, peb, pidev = inputs(PROMPT)

    e2e = _time(lambda: layer(xs, input_ids=ids, position_embeddings=peb,
                              position_ids=pidev, attention_mask=None,
                              past_key_values=caches))

    attn = layer.self_attn
    hidden = patches._stage(torch.randn(BATCH, 1, cfg.hidden_size,
                                       dtype=torch.bfloat16), DEV)
    # The compressor's own input projections, batched the way the model does it.
    comp = attn.compressor
    ckv = comp.kv_proj(hidden)
    cgate = comp.gate_proj(hidden)
    # HCA has no indexer; its compressor takes the same per-row call.
    searcher = getattr(comp, "indexer", None)
    ikv = searcher.kv_proj(hidden) if searcher is not None else None
    igate = searcher.gate_proj(hidden) if searcher is not None else None

    def compress_one(r):
        comp(hidden[r : r + 1], None, pidev[r : r + 1], caches[r], LAYER,
             need_bias=False, kv=ckv[r : r + 1], gate=cgate[r : r + 1],
             ikv=None if ikv is None else ikv[r : r + 1],
             igate=None if igate is None else igate[r : r + 1])

    all_rows = _time(lambda: [compress_one(r) for r in range(BATCH)])

    def index_one(r):
        searcher(hidden[r : r + 1], None, pidev[r : r + 1], caches[r], LAYER,
                 select=False, kv=ikv[r : r + 1], gate=igate[r : r + 1])

    idx_rows = _time(lambda: [index_one(r) for r in range(BATCH)]) if searcher is not None else 0.0

    print(f"layer {LAYER}, batch {BATCH}, prompt {PROMPT}  (ms per step, no section marks)")
    print(f"  e2e layer                 {e2e:7.2f}")
    print(f"  8x compressor             {all_rows:7.2f}  ({all_rows / BATCH:.2f}/row)")
    if searcher is not None:
        print(f"  8x indexer only           {idx_rows:7.2f}  ({idx_rows / BATCH:.2f}/row)")
    print(f"  non-compressor remainder  {e2e - all_rows:7.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
