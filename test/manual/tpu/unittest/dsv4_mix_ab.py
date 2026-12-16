"""A/B the fused mHC mix (`mhc_post`) against the broadcast chain.

`DSV4_SGL_MIX_OP=0` restores `post * x + _mix_streams(comb, hidden)`. The op
accumulates in fp32 where the chain multiplies and sums in bf16, so expect
small differences rather than bit-equality. Runs both on one real CSA layer
over identical caches and inputs (prefill + decode steps) and reports the
output difference and the timing of each.

    USE_PPL=1 python3 unittest/dsv4_mix_ab.py [layer] [steps]
"""

import os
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
BATCH = 4
PROMPT = 64
LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
STEPS = int(sys.argv[2]) if len(sys.argv) > 2 else 8


def _cmp(tag, a, b):
    diff = (a - b).abs()
    cos = torch.nn.functional.cosine_similarity(
        a.flatten(), b.flatten(), dim=0).item()
    exact = (a == b).float().mean().item() * 100.0
    print(f"    {tag}: maxdiff {diff.max().item():.4g}  rel "
          f"{(diff.max() / max(1e-9, b.abs().max().item())).item():.2e}  "
          f"cos {cos:.8f}  exact {exact:5.1f}%", flush=True)
    return cos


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

    def prefill(cache, n, x, mix_op):
        os.environ["DSV4_SGL_MIX_OP"] = mix_op
        pid = patches._stage(torch.arange(n).unsqueeze(0), DEV)
        pe = {k: rotary(torch.zeros(1, n, cfg.hidden_size, dtype=torch.bfloat16).to(DEV),
                        position_ids=pid, layer_type=k) for k in ("main", "compress")}
        layer(x, input_ids=torch.zeros(1, n, dtype=torch.int64, device=DEV),
              position_embeddings=pe, position_ids=pid, attention_mask=None,
              past_key_values=cache)

    def step(caches, past, xs, mix_op):
        os.environ["DSV4_SGL_MIX_OP"] = mix_op
        pidev = patches._stage(torch.full((BATCH, 1), past, dtype=torch.long), DEV)
        pe = {k: rotary(torch.zeros(BATCH, 1, cfg.hidden_size, dtype=torch.bfloat16).to(DEV),
                        position_ids=pidev, layer_type=k) for k in ("main", "compress")}
        ids = torch.zeros(BATCH, 1, dtype=torch.int64, device=DEV)
        out = layer(xs, input_ids=ids, position_embeddings=pe, position_ids=pidev,
                    attention_mask=None, past_key_values=caches)
        return out[0] if isinstance(out, tuple) else out

    torch.manual_seed(0)
    pre_x = [patches._stage(torch.randn(1, PROMPT + i, cfg.hc_mult, cfg.hidden_size,
                                        dtype=torch.bfloat16), DEV) for i in range(BATCH)]
    step_x = [patches._stage(torch.randn(BATCH, 1, cfg.hc_mult, cfg.hidden_size,
                                         dtype=torch.bfloat16), DEV) for _ in range(STEPS)]
    caches_a = [DynamicCache(config=cfg) for _ in range(BATCH)]
    for i, c in enumerate(caches_a):
        prefill(c, PROMPT + i, pre_x[i], "1")
    caches_b = [DynamicCache(config=cfg) for _ in range(BATCH)]
    for i, c in enumerate(caches_b):
        prefill(c, PROMPT + i, pre_x[i].clone(), "0")
    torch.tpu.synchronize()

    worst = 1.0
    for i in range(STEPS):
        past = PROMPT + i
        a = step(caches_a, past, step_x[i], "1")
        b = step(caches_b, past, step_x[i].clone(), "0")
        torch.tpu.synchronize()
        print(f"  step {i} (pos {past})", flush=True)
        worst = min(worst, _cmp("out", a.float().cpu(), b.float().cpu()))

    # Timing: two separate rounds over the same decode step, alternating, so
    # drift affects both equally.
    def timed(mix_op):
        t0 = time.perf_counter()
        for _ in range(10):
            step(caches_a, PROMPT, step_x[0], mix_op)
        torch.tpu.synchronize()
        return (time.perf_counter() - t0) / 10 * 1000

    t1 = [timed("1") for _ in range(2)]
    t0 = [timed("0") for _ in range(2)]
    print(f"  layer forward: mix_op=1 {min(t1):.3f} ms   mix_op=0 {min(t0):.3f} ms")
    os.environ.pop("DSV4_SGL_MIX_OP", None)
    print("PASS" if worst > 0.99999 else "FAIL")
    return 0 if worst > 0.99999 else 1


if __name__ == "__main__":
    sys.exit(main())
