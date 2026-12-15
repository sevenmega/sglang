"""A/B the held-token compressor path against the per-step concatenation.

`DSV4_SGL_COMP_HOLD=0` restores the old decode behaviour (concatenate the new
token into the buffer every step, then peel). This runs both on one real layer
over identical caches and inputs -- including the steps that close a window --
and requires bit-identical outputs at every step.

    USE_PPL=1 python3 unittest/dsv4_comp_hold_ab.py [layer] [steps]
"""

import os
import sys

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
BATCH = 4
PROMPT = 64
LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 10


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

    def prefill(cache, n, x):
        pid = patches._stage(torch.arange(n).unsqueeze(0), DEV)
        pe = {k: rotary(torch.zeros(1, n, cfg.hidden_size, dtype=torch.bfloat16).to(DEV),
                        position_ids=pid, layer_type=k) for k in ("main", "compress")}
        layer(x, input_ids=torch.zeros(1, n, dtype=torch.int64, device=DEV),
              position_embeddings=pe, position_ids=pid, attention_mask=None,
              past_key_values=cache)

    def step(caches, past, xs):
        pidev = patches._stage(torch.full((BATCH, 1), past, dtype=torch.long), DEV)
        pe = {k: rotary(torch.zeros(BATCH, 1, cfg.hidden_size, dtype=torch.bfloat16).to(DEV),
                        position_ids=pidev, layer_type=k) for k in ("main", "compress")}
        ids = torch.zeros(BATCH, 1, dtype=torch.int64, device=DEV)
        out = layer(xs, input_ids=ids, position_embeddings=pe, position_ids=pidev,
                    attention_mask=None, past_key_values=caches)
        return out[0] if isinstance(out, tuple) else out

    # Identical inputs for both sides, or the comparison says nothing.
    torch.manual_seed(0)
    pre_x = [patches._stage(torch.randn(1, PROMPT + i, cfg.hc_mult, cfg.hidden_size,
                                        dtype=torch.bfloat16), DEV) for i in range(BATCH)]
    step_x = [patches._stage(torch.randn(BATCH, 1, cfg.hc_mult, cfg.hidden_size,
                                         dtype=torch.bfloat16), DEV) for _ in range(STEPS)]

    # Different prefill lengths put the rows on different window phases.
    caches_a = [DynamicCache(config=cfg) for _ in range(BATCH)]
    for i, c in enumerate(caches_a):
        prefill(c, PROMPT + i, pre_x[i])
    torch.tpu.synchronize()
    caches_b = [DynamicCache(config=cfg) for _ in range(BATCH)]
    for i, c in enumerate(caches_b):
        prefill(c, PROMPT + i, pre_x[i].clone())
    torch.tpu.synchronize()

    ok = True
    for i in range(STEPS):
        past = PROMPT + i
        os.environ["DSV4_SGL_COMP_HOLD"] = "1"
        a = step(caches_a, past, step_x[i]).float().cpu()
        os.environ["DSV4_SGL_COMP_HOLD"] = "0"
        b = step(caches_b, past, step_x[i].clone()).float().cpu()
        os.environ["DSV4_SGL_COMP_HOLD"] = "1"
        diff = (a - b).abs().max().item()
        if diff != 0.0:
            ok = False
        print(f"  step {i:2d} (pos {past}) maxdiff {diff:.4g}", flush=True)
    print("EXACT" if ok else "DIFFERS")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
