"""A/B two prefills packed into one pass against running them separately.

Each request has its own fresh cache and its own 24-token prompt. The packed
run puts both prompts end to end through one layer (attention per segment, the
rest over all rows); the reference runs one layer per request. Compares each
request's last-row output.

    USE_PPL=1 python3 unittest/bench_pack_prefill.py [layer]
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
LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 2
import os
LENS = tuple(int(x) for x in os.environ.get("PACK_LENS", "24,24").split(","))


def _prompt(cfg, n, seed):
    torch.manual_seed(seed)
    return torch.randn(1, n, cfg.hc_mult, cfg.hidden_size, dtype=torch.bfloat16)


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

    from transformers.masking_utils import create_sliding_window_causal_mask

    class _LenCache(DynamicCache):
        def __init__(self, cfg, n):
            super().__init__(config=cfg)
            self._len = n

        def get_seq_length(self, layer_idx=0):
            return self._len

        def get_mask_sizes(self, query_length, layer_idx):
            return self._len + query_length, 0

    def mask_for(n):
        pos = torch.arange(n).unsqueeze(0)
        return create_sliding_window_causal_mask(
            config=cfg, inputs_embeds=torch.zeros(1, n, cfg.hidden_size),
            attention_mask=None, past_key_values=_LenCache(cfg, 0), position_ids=pos)

    def run_one(n, seed):
        c = DynamicCache(config=cfg)
        x = _prompt(cfg, n, seed).to(DEV)
        pos = patches._stage(torch.arange(n).unsqueeze(0), DEV)
        pe = {k: rotary(x, position_ids=pos, layer_type=k) for k in ("main", "compress")}
        out = layer(x, input_ids=torch.zeros(1, n, dtype=torch.int64, device=DEV),
                    position_embeddings=pe, position_ids=pos,
                    attention_mask=patches._stage(mask_for(n), DEV), past_key_values=c)
        torch.tpu.synchronize()
        return out, c

    # Reference: one call per request.
    refs, ref_caches = [], []
    for i, n in enumerate(LENS):
        o, c = run_one(n, 31 + i)
        refs.append(o)
        ref_caches.append(c)

    # Packed: both prompts end to end through one layer.
    xs = [_prompt(cfg, n, 31 + i) for i, n in enumerate(LENS)]
    ids = torch.zeros(1, sum(LENS), dtype=torch.int64, device=DEV)
    pos = patches._stage(torch.cat([torch.arange(n) for n in LENS]).unsqueeze(0), DEV)
    packed_x = patches._stage(torch.cat(xs, dim=1), DEV)
    pe = {k: rotary(packed_x, position_ids=pos, layer_type=k) for k in ("main", "compress")}
    caches = [DynamicCache(config=cfg) for _ in LENS]
    host_masks = [mask_for(n) for n in LENS]          # as PackedBatch carries them
    masks = [patches._stage(m, DEV) for m in host_masks]  # as _run_layers stages them
    segs, off = [], 0
    for n in LENS:
        segs.append((off, off + n))
        off += n
    packed = tp.PackedBatch(caches, segs, host_masks)
    out = layer(packed_x, input_ids=ids, position_embeddings=pe, position_ids=pos,
                attention_mask=masks, past_key_values=packed)
    torch.tpu.synchronize()

    worst = 1.0
    for i, (s, e) in enumerate(segs):
        a = refs[i].reshape(-1).float()
        b = out[:, s:e].reshape(-1).float()
        cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
        rel = (a - b).pow(2).sum().sqrt().item() / (a.pow(2).sum().sqrt().item() or 1.0)
        print(f"  request {i}: cos {cos:.7f}  rel {rel:.2e}  "
              f"maxabs {(a - b).abs().max().item():.2e}", flush=True)
        worst = min(worst, cos)

    t_sep = _time(lambda: [run_one(n, 31 + i) for i, n in enumerate(LENS)], iters=2)
    def packed_call():
        cs = [DynamicCache(config=cfg) for _ in LENS]
        layer(packed_x, input_ids=ids, position_embeddings=pe, position_ids=pos,
              attention_mask=masks, past_key_values=tp.PackedBatch(cs, segs, masks))
    t_pack = _time(packed_call, iters=2)
    print(f"  {len(LENS)} prefills: separate {t_sep:7.2f} ms   packed {t_pack:7.2f} ms"
          f"   speedup {t_sep / t_pack:4.2f}x", flush=True)
    return 0 if worst > 0.99 else 1


if __name__ == "__main__":
    sys.exit(main())
