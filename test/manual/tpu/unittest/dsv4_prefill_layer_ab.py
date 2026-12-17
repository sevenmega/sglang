"""A/B the fused prefill attention op against the classic torch chain.

`DSV4_SGL_MQA_PREFILL=0` restores `_classic_attention`'s five-stage chain.
Both paths run on one real layer (a CSA and an HCA layer by default) over
identical weights, the same prompt and a fresh cache each time, and the
prefill outputs plus the decode ring the next step reads are compared.

The kernel computes softmax in its own fp32 online path, so a few elements
may differ by a couple of bf16 ulps; cos >= 0.9999 is the pass bar.

    USE_PPL=1 python3 unittest/dsv4_prefill_layer_ab.py [prompt] [layers...]
"""

import os
import sys
import time

import torch
import torch_tpu  # noqa: F401
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_sliding_window_causal_mask


class _LenCache(DynamicCache):
    """DynamicCache reporting a fixed length, for mask construction only."""

    def __init__(self, seq_len, config):
        super().__init__(config=config)
        self._len = seq_len

    def get_seq_length(self, layer_idx=0):
        return self._len

    def get_mask_sizes(self, query_length, layer_idx):
        return self._len + query_length, 0


def make_mask(cfg, n):
    pos = torch.arange(n).unsqueeze(0)
    return pos, create_sliding_window_causal_mask(
        config=cfg,
        inputs_embeds=torch.zeros(1, n, cfg.hidden_size),
        attention_mask=None,
        past_key_values=_LenCache(0, cfg),
        position_ids=pos,
    )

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
PROMPT = int(sys.argv[1]) if len(sys.argv) > 1 else 256
LAYERS = [int(a) for a in sys.argv[2:]] or [12, 13]


def _cmp(tag, a, b):
    af = a.detach().float().flatten()
    bf = b.detach().float().flatten()
    cos = torch.nn.functional.cosine_similarity(af, bf, dim=0).item()
    md = (af - bf).abs().max().item()
    print(f"    {tag}: cos {cos:.8f} maxdiff {md:.4g}", flush=True)
    return cos


def main():
    patches.apply()
    tp.apply()
    cfg = DeepseekV4Config.from_pretrained(CKPT)
    cfg._attn_implementation_internal = "eager"
    ck = checkpoint.Checkpoint(CKPT)
    rotary = hf.DeepseekV4RotaryEmbedding(cfg).eval()
    worst = 1.0
    for layer_idx in LAYERS:
        layer = hf.DeepseekV4DecoderLayer(cfg, layer_idx).eval().to(torch.bfloat16)
        tp.load_layer(ck, layer, layer_idx, cfg, 0, 8)
        tp.shard_layer(layer, cfg, 0, 8)
        loader.upload(layer, DEV)

        torch.manual_seed(1234 + layer_idx)
        x = patches._stage(torch.randn(1, PROMPT, cfg.hc_mult, cfg.hidden_size,
                                       dtype=torch.bfloat16), DEV)
        _, mask = make_mask(cfg, PROMPT)

        def prefill(cache, mode):
            os.environ["DSV4_SGL_MQA_PREFILL"] = mode
            n = PROMPT
            pid = patches._stage(torch.arange(n).unsqueeze(0), DEV)
            pe = {k: rotary(torch.zeros(1, n, cfg.hidden_size, dtype=torch.bfloat16).to(DEV),
                            position_ids=pid, layer_type=k) for k in ("main", "compress")}
            out = layer(x, input_ids=torch.zeros(1, n, dtype=torch.int64, device=DEV),
                        position_embeddings=pe, position_ids=pid,
                        attention_mask=patches._stage(mask, DEV),
                        past_key_values=cache)
            return out[0] if isinstance(out, tuple) else out

        torch.manual_seed(1234 + layer_idx)
        caches = {m: DynamicCache(config=cfg) for m in ("1", "0")}
        outs = {}
        for m, c in caches.items():
            outs[m] = prefill(c, m).clone()
            torch.tpu.synchronize()
        print(f"  layer {layer_idx} ({type(layer.self_attn.compressor).__name__ if layer.self_attn.compressor else 'none'}):", flush=True)
        worst = min(worst, _cmp("prefill out", outs["1"].float().cpu(), outs["0"].float().cpu()))
        # The decode ring the next decode step reads must match too.
        rings = []
        for m, c in caches.items():
            cl = c.layers[layer_idx]
            rings.append(getattr(cl, "_mqa_win", torch.empty(0)).clone())
        if rings[0].numel():
            worst = min(worst, _cmp("decode ring", rings[0].float().cpu(), rings[1].float().cpu()))

        os.environ["DSV4_SGL_MQA_PREFILL"] = "1"
        reps = 10
        t0 = time.perf_counter()
        for _ in range(reps):
            prefill(DynamicCache(config=cfg), "1")
        torch.tpu.synchronize()
        print(f"    fused prefill: {(time.perf_counter() - t0) / reps * 1000:.2f} ms/layer", flush=True)
    print("PASS" if worst > 0.9999 else "FAIL")
    return 0 if worst > 0.9999 else 1


if __name__ == "__main__":
    sys.exit(main())
