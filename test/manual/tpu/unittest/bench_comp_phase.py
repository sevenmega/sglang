"""Per-call cost of one row's compressor across a window cycle, on the board.

`bench_comp_split.py` averages four calls per row, so it mixes the step that
closes a window (and emits an entry) with the three that do not. This times
each of them separately; every call is followed by a sync, and an empty-lambda
baseline of the same shape is reported so the sync cost can be subtracted.

    USE_PPL=1 python3 unittest/bench_comp_phase.py [layer]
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
PROMPT = 64
CALLS = 12
LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12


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

    cache = DynamicCache(config=cfg)
    pid = patches._stage(torch.arange(PROMPT).unsqueeze(0), DEV)
    pe = {k: rotary(torch.zeros(1, PROMPT, cfg.hidden_size, dtype=torch.bfloat16).to(DEV),
                    position_ids=pid, layer_type=k) for k in ("main", "compress")}
    x = patches._stage(torch.randn(1, PROMPT, cfg.hc_mult, cfg.hidden_size,
                                   dtype=torch.bfloat16), DEV)
    layer(x, input_ids=torch.zeros(1, PROMPT, dtype=torch.int64, device=DEV),
          position_embeddings=pe, position_ids=pid, attention_mask=None,
          past_key_values=cache)
    torch.tpu.synchronize()

    comp = layer.self_attn.compressor
    hidden = patches._stage(torch.randn(1, 1, cfg.hidden_size, dtype=torch.bfloat16), DEV)
    pidev = patches._stage(torch.full((1, 1), PROMPT, dtype=torch.long), DEV)

    ckv = comp.kv_proj(hidden)
    cgate = comp.gate_proj(hidden)
    ikv = comp.indexer.kv_proj(hidden)
    igate = comp.indexer.gate_proj(hidden)

    def one_call():
        # The model hands these in already projected (they run batched), so
        # time the compressor proper rather than two extra matmuls.
        comp(hidden, None, pidev, cache, LAYER, need_bias=False,
             kv=ckv, gate=cgate, ikv=ikv, igate=igate)

    def timed(fn):
        t0 = time.perf_counter()
        fn()
        torch.tpu.synchronize()
        return (time.perf_counter() - t0) * 1000

    base = [timed(lambda: None) for _ in range(4)]
    print(f"layer {LAYER}, one row, prompt {PROMPT}")
    print(f"  sync baseline        {min(base):6.2f} ms")
    rate = comp.compress_rate
    for i in range(CALLS):
        buf = cache.layers[LAYER].buffer_kv["compressor"]
        # A partly filled window is held as a list of pending token slices.
        n = (len(buf) if isinstance(buf, list)
             else 0 if buf is None else buf.shape[1])
        ms = timed(one_call)
        print(f"  call {i:2d} buf {n}/{rate}  {ms:6.2f} ms", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
