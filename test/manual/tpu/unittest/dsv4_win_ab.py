"""A/B the fused window-build op against the per-op torch build.

`DSV4_SGL_WIN_OP=0` restores the torch reference window build (softmax-gated
slot sum, RMSNorm, interleaved RoPE, overlap update). This runs both on one
real CSA layer over identical caches and inputs -- including the steps that
close a window -- and compares the layer output and the cache's compressed
entries and overlap state at every step.

The kernel emulates the reference bf16 roundings (gate + bias, softmax probs,
weighted products, RMSNorm output, rope output) but computes exp/rsqrt/div in
its own fp32 path, so a few elements may differ by one bf16 ulp.

    USE_PPL=1 python3 unittest/dsv4_win_ab.py [layer] [steps]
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


def _cmp(tag, a, b):
    af = a.detach().float().flatten()
    bf = b.detach().float().flatten()
    diff = (af - bf).abs()
    md = diff.max().item()
    cos = torch.nn.functional.cosine_similarity(af, bf, dim=0).item()
    exact = (a == b).float().mean().item() * 100.0
    print(f"    {tag}: maxdiff {md:.4g} cos {cos:.8f} exact {exact:5.1f}%", flush=True)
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

    def prefill(cache, n, x, win_op):
        os.environ["DSV4_SGL_WIN_OP"] = win_op
        pid = patches._stage(torch.arange(n).unsqueeze(0), DEV)
        pe = {k: rotary(torch.zeros(1, n, cfg.hidden_size, dtype=torch.bfloat16).to(DEV),
                        position_ids=pid, layer_type=k) for k in ("main", "compress")}
        layer(x, input_ids=torch.zeros(1, n, dtype=torch.int64, device=DEV),
              position_embeddings=pe, position_ids=pid, attention_mask=None,
              past_key_values=cache)

    def step(caches, past, xs, win_op):
        os.environ["DSV4_SGL_WIN_OP"] = win_op
        pidev = patches._stage(torch.full((BATCH, 1), past, dtype=torch.long), DEV)
        pe = {k: rotary(torch.zeros(BATCH, 1, cfg.hidden_size, dtype=torch.bfloat16).to(DEV),
                        position_ids=pidev, layer_type=k) for k in ("main", "compress")}
        ids = torch.zeros(BATCH, 1, dtype=torch.int64, device=DEV)
        out = layer(xs, input_ids=ids, position_embeddings=pe, position_ids=pidev,
                    attention_mask=None, past_key_values=caches)
        return out[0] if isinstance(out, tuple) else out

    def cache_state(cache):
        cl = cache.layers[LAYER]
        return {
            "compressor": cl.compressed_kv.get("compressor"),
            "indexer": cl.compressed_kv.get("indexer"),
            "ov_kv_c": cl.overlap_kv.get("compressor"),
            "ov_gate_c": cl.overlap_gate.get("compressor"),
            "ov_kv_i": cl.overlap_kv.get("indexer"),
            "ov_gate_i": cl.overlap_gate.get("indexer"),
        }

    torch.manual_seed(0)
    pre_x = [patches._stage(torch.randn(1, PROMPT + i, cfg.hc_mult, cfg.hidden_size,
                                        dtype=torch.bfloat16), DEV) for i in range(BATCH)]
    step_x = [patches._stage(torch.randn(BATCH, 1, cfg.hc_mult, cfg.hidden_size,
                                         dtype=torch.bfloat16), DEV) for _ in range(STEPS)]

    # Different prefill lengths put the rows on different window phases.
    caches_a = [DynamicCache(config=cfg) for _ in range(BATCH)]
    for i, c in enumerate(caches_a):
        prefill(c, PROMPT + i, pre_x[i], "1")
    torch.tpu.synchronize()
    caches_b = [DynamicCache(config=cfg) for _ in range(BATCH)]
    for i, c in enumerate(caches_b):
        prefill(c, PROMPT + i, pre_x[i].clone(), "0")
    torch.tpu.synchronize()

    print("prefill cache compare:", flush=True)
    worst = 1.0
    for name, va in cache_state(caches_a[0]).items():
        vb = cache_state(caches_b[0])[name]
        if va is None or vb is None:
            continue
        worst = min(worst, _cmp(name, va.cpu(), vb.cpu()))

    for i in range(STEPS):
        past = PROMPT + i
        a = step(caches_a, past, step_x[i], "1")
        b = step(caches_b, past, step_x[i].clone(), "0")
        torch.tpu.synchronize()
        a, b = a.float().cpu(), b.float().cpu()
        print(f"  step {i:2d} (pos {past})", flush=True)
        worst = min(worst, _cmp("out", a, b))
        for bi, (ca, cb) in enumerate(zip(caches_a, caches_b)):
            sa, sb = cache_state(ca), cache_state(cb)
            for name, va in sa.items():
                vb = sb[name]
                if va is None or vb is None:
                    assert va is None and vb is None, f"{name}: one side is None"
                    continue
                worst = min(worst, _cmp(f"r{bi}.{name}", va.cpu(), vb.cpu()))
    print("PASS" if worst > 0.99999 else "FAIL")
    return 0 if worst > 0.99999 else 1


if __name__ == "__main__":
    sys.exit(main())
