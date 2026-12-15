"""A/B one decoder layer batched over 8 requests against 8 single-row calls.

Each request gets its own cache, prefilled with the same 64 tokens through the
layer (which seeds that request's window ring and compressor buffers). One set
of caches then runs one decode row per request, the other the same eight rows
in a single call, and the outputs are compared.

    USE_PPL=1 python3 unittest/bench_batch_layer.py [layer]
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
LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 2


def _io(cfg, n, past, seed):
    pid = torch.full((1, n), past, dtype=torch.long) + torch.arange(n).unsqueeze(0)
    pe = {
        k: rotary(torch.zeros(1, n, cfg.hidden_size, dtype=torch.bfloat16).to(DEV),
                  position_ids=patches._stage(pid, DEV), layer_type=k)
        for k in ("main", "compress")
    }
    return pe, patches._stage(pid, DEV)


def _decoder_input(cfg, n, seed):
    torch.manual_seed(seed)
    hs = torch.randn(1, n, cfg.hc_mult, cfg.hidden_size, dtype=torch.bfloat16)
    return patches._stage(hs, DEV)


def _time(fn, iters=3):
    fn()
    torch.tpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.tpu.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def main():
    global rotary
    patches.apply()
    tp.apply()
    cfg = DeepseekV4Config.from_pretrained(CKPT)
    cfg._attn_implementation_internal = "eager"
    ck = checkpoint.Checkpoint(CKPT)
    layer = hf.DeepseekV4DecoderLayer(cfg, LAYER).eval().to(torch.bfloat16)
    tp.load_layer(ck, layer, LAYER, cfg, 0, 8)
    tp.shard_layer(layer, cfg, 0, 8)
    loader.upload(layer, DEV)
    rotary = hf.DeepseekV4RotaryEmbedding(cfg).eval()

    # Two identical sets of request caches: prefill 64 tokens through the layer.
    def build():
        caches = [DynamicCache(config=cfg) for _ in range(BATCH)]
        for r, c in enumerate(caches):
            ids = _decoder_input(cfg, PROMPT, 100 + r)
            pe, pos = _io(cfg, PROMPT, 0, 0)
            layer(ids, input_ids=torch.zeros(1, PROMPT, dtype=torch.int64, device=DEV),
                  position_embeddings=pe, position_ids=pos, attention_mask=None,
                  past_key_values=c)
        torch.tpu.synchronize()
        return caches

    caches_ref = build()
    caches_batch = build()
    print(f"layer {LAYER}: {BATCH} requests, {PROMPT}-token prefill", flush=True)

    # Reference: one decode row per request, one call each, STEPS steps so the
    # rings advance (the batched run must track the same slots).
    STEPS = 3
    outs = [None] * BATCH
    for step in range(STEPS):
        for r, c in enumerate(caches_ref):
            x = _decoder_input(cfg, 1, 200 + r + 10 * step)
            pe, pos = _io(cfg, 1, PROMPT + step, 0)
            outs[r] = layer(x, input_ids=torch.zeros(1, 1, dtype=torch.int64, device=DEV),
                            position_embeddings=pe, position_ids=pos,
                            attention_mask=None, past_key_values=c)
        torch.tpu.synchronize()

    # Batched: the same rows in one call per step, with the cache list.
    batched = None
    for step in range(STEPS):
        xs = torch.cat([_decoder_input(cfg, 1, 200 + r + 10 * step) for r in range(BATCH)], dim=0)
        ids = torch.zeros(BATCH, 1, dtype=torch.int64, device=DEV)
        pos = patches._stage(torch.full((BATCH, 1), PROMPT + step, dtype=torch.long), DEV)
        pe = {k: rotary(torch.zeros(BATCH, 1, cfg.hidden_size, dtype=torch.bfloat16).to(DEV),
                        position_ids=pos, layer_type=k) for k in ("main", "compress")}
        batched = layer(xs, input_ids=ids, position_embeddings=pe, position_ids=pos,
                        attention_mask=None, past_key_values=caches_batch)
        torch.tpu.synchronize()

    ref = torch.cat([o.reshape(1, -1) for o in outs], dim=0)
    a = ref.reshape(-1).float()
    b = batched.reshape(-1).float()
    cos = torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
    rel = (a - b).pow(2).sum().sqrt().item() / (a.pow(2).sum().sqrt().item() or 1.0)
    print(f"  batched vs per-request: cos {cos:.7f}  rel {rel:.2e}  "
          f"maxabs {(a - b).abs().max().item():.2e}", flush=True)

    import os as _os
    for tag in ("1", "0", "1", "0"):
        _os.environ["DSV4_SGL_MQA_POOL"] = tag
        t = _time(lambda: layer(xs, input_ids=ids, position_embeddings=pe,
                                position_ids=pos, attention_mask=None,
                                past_key_values=caches_batch), iters=2)
        print(f"  pooled={tag}: {t:7.2f} ms", flush=True)
    _os.environ["DSV4_SGL_MQA_POOL"] = "1"

    t_ref = _time(lambda: [layer(_decoder_input(cfg, 1, 200 + r),
                                 input_ids=torch.zeros(1, 1, dtype=torch.int64, device=DEV),
                                 position_embeddings=pe, position_ids=pos[:1],
                                 attention_mask=None, past_key_values=caches_ref[r])
                           for r in range(BATCH)], iters=2)
    t_batch = _time(lambda: layer(xs, input_ids=ids, position_embeddings=pe,
                                  position_ids=pos, attention_mask=None,
                                  past_key_values=caches_batch), iters=2)
    print(f"  {BATCH} requests: per-request {t_ref:7.3f} ms   batched {t_batch:7.3f} ms"
          f"   speedup {t_ref / t_batch:4.2f}x", flush=True)

    if patches.SECT:
        patches.SECT.clear()
        for _ in range(3):
            layer(xs, input_ids=ids, position_embeddings=pe, position_ids=pos,
                  attention_mask=None, past_key_values=caches_batch)
            torch.tpu.synchronize()
        print("  sections ms/step: " + " ".join(
            f"{k} {v / 3 * 1000:.1f}" for k, v in sorted(patches.SECT.items())), flush=True)
        patches.SECT.clear()
    return 0 if cos > 0.99 else 1


if __name__ == "__main__":
    sys.exit(main())
