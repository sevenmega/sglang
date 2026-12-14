"""Does batching rows pay? One layer's batch-agnostic halves, 1 vs 8 rows.

The decode step runs one request per forward. Batching the 8 requests into one
pass only helps if the per-op launch cost dominates over per-row cost, in which
case 8 rows in one call costs about the same as 1 row. This times the parts
that are already row-agnostic (mHC blocks, MoE, stream mixes) both ways, plus
the full layer through the prefill path as a sanity check.

    USE_PPL=1 python3 unittest/bench_batch_rows.py [layer]
"""

import sys
import time

import torch
import torch_tpu  # noqa: F401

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
LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 3


def _time(fn, iters=5):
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
    layer = hf.DeepseekV4DecoderLayer(cfg, LAYER).eval().to(torch.bfloat16)
    tp.load_layer(ck, layer, LAYER, cfg, 0, 8)
    tp.shard_layer(layer, cfg, 0, 8)
    loader.upload(layer, DEV)

    hidden = cfg.hidden_size
    print(f"layer {LAYER}: one call at N rows vs N calls at 1 row")
    for rows in (1, 8):
        torch.manual_seed(11)
        xN = torch.randn(rows, 1, hidden, dtype=torch.bfloat16).to(DEV)
        idsN = torch.zeros(rows, 1, dtype=torch.int64, device=DEV)
        ids1 = torch.zeros(1, 1, dtype=torch.int64, device=DEV)

        def one_call():
            layer.mlp(xN, input_ids=idsN)

        def n_calls():
            for r in range(rows):
                layer.mlp(xN[r : r + 1], input_ids=ids1)

        t1 = _time(one_call)
        tn = _time(n_calls)
        print(f"  mlp        rows={rows}: one call {t1:7.3f} ms   "
              f"{rows} calls {tn:7.3f} ms   ratio {tn / t1:5.2f}x")

    # Whole layer, rows as one sequence (the classic attention path: the fused
    # core is decode-only and asserts one row). Same ops, T rows vs 1.
    import transformers.cache_utils as cu

    rotary = hf.DeepseekV4RotaryEmbedding(cfg).eval()

    for rows in (1, 8):
        torch.manual_seed(21)
        xN = torch.randn(1, rows, cfg.hc_mult, hidden, dtype=torch.bfloat16).to(DEV)
        idsN = torch.zeros(1, rows, dtype=torch.int64, device=DEV)
        pos = torch.arange(rows).unsqueeze(0).to(DEV)
        pe = {k: rotary(xN, position_ids=pos, layer_type=k)
              for k in ("main", "compress")}

        def one_call():
            cache = cu.DynamicCache(config=cfg)
            layer(xN, input_ids=idsN, position_embeddings=pe, position_ids=pos,
                  attention_mask=None, past_key_values=cache)

        def n_calls():
            for r in range(rows):
                cache = cu.DynamicCache(config=cfg)
                pe_r = {k: (pe[k][0][:, r : r + 1], pe[k][1][:, r : r + 1]) for k in pe}
                layer(xN[:, r : r + 1], input_ids=idsN[:, r : r + 1],
                      position_embeddings=pe_r, position_ids=pos[:, r : r + 1],
                      attention_mask=None, past_key_values=cache)

        t1 = _time(one_call, iters=3)
        tn = _time(n_calls, iters=3)
        print(f"  layer      rows={rows}: one call {t1:7.3f} ms   "
              f"{rows} calls {tn:7.3f} ms   ratio {tn / t1:5.2f}x")

    return 0


if __name__ == "__main__":
    sys.exit(main())
