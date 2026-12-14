"""Per-section decode timing for one real DSV4 attention layer.

`tp._attention_forward` carries `patches._mark` calls for each stage (input
projections, both rotaries, the KV-cache update, the compressor, the mask
assembly, eager attention, the inverse rotary, the grouped output projections
and the all-reduce). This loads layers from the checkpoint at world size 1,
fills a 64-token cache with one prefill pass, then times a few 1-token decode
steps and prints the mean per section.

    DSV4_SGL_SECT=1 USE_PPL=1 python3 unittest/dsv4_attn_profile.py [layers...]
"""

import os
import sys

import torch
import torch_tpu  # noqa: F401  registers the tpu device with torch
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_sliding_window_causal_mask

sys.path.insert(0, "/workspace/sglang/test/manual/tpu")
os.environ.setdefault("DSV4_SGL_SECT", "1")
import dsv4_tpu.patches as patches  # noqa: E402
import dsv4_tpu.tp as tp  # noqa: E402
from dsv4_tpu import checkpoint, loader  # noqa: E402
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf  # noqa: E402
from transformers.models.deepseek_v4.configuration_deepseek_v4 import (  # noqa: E402
    DeepseekV4Config,
)

CKPT = "/data/models/DeepSeek-V4-Flash-FP8"
DEV = "tpu:0"
# 2200 tokens crosses the CSA index_topk boundary (512 entries of 4 tokens).
PROMPT = int(os.environ.get("DSV4_ATTN_PROMPT", "64"))
STEPS = int(os.environ.get("DSV4_ATTN_STEPS", "4"))


class _LenCache(DynamicCache):
    """DynamicCache reporting a fixed length, for mask construction only."""

    def __init__(self, config, seq_len):
        super().__init__(config=config)
        self._len = seq_len

    def get_seq_length(self, layer_idx=0):
        return self._len

    def get_mask_sizes(self, query_length, layer_idx):
        return self._len + query_length, 0


def _build_layer(cfg, ck, idx):
    layer = hf.DeepseekV4DecoderLayer(cfg, idx).eval().to(torch.bfloat16)
    # One rank of the real TP=8 layout, at both load and shard time: the
    # projections, head count and sinks then match serving, so per-op costs do.
    tp.load_layer(ck, layer, idx, cfg, 0, 8)
    tp.shard_layer(layer, cfg, 0, 8)
    loader.upload(layer, DEV)
    return layer


def _mask(cfg, seq, past):
    pos = torch.arange(seq).unsqueeze(0) + past
    mask = create_sliding_window_causal_mask(
        config=cfg,
        inputs_embeds=torch.zeros(1, seq, cfg.hidden_size),
        attention_mask=None,
        past_key_values=_LenCache(cfg, past),
        position_ids=pos,
    )
    return pos, patches._stage(mask, DEV)


def _run(layer, cfg, rotary, cache, seq, past):
    # Deterministic per (seq, past) so the A/B runs see identical inputs.
    torch.manual_seed(seq * 100003 + past)
    streams = patches._stage(
        torch.randn(1, seq, cfg.hc_mult, cfg.hidden_size, dtype=torch.bfloat16), DEV
    )
    pos, mask = _mask(cfg, seq, past)
    pe = {
        k: rotary(streams, position_ids=pos, layer_type=k)
        for k in ("main", "compress")
    }
    ids = torch.randint(0, cfg.vocab_size, (1, seq), device=DEV)
    return layer(
        streams,
        input_ids=ids,
        position_embeddings=pe,
        position_ids=pos,
        attention_mask=mask,
        past_key_values=cache,
    )


def _profile(layer, cfg, rotary, idx, mqa="1"):
    print(f"layer {idx}  (prompt {PROMPT}, decode {STEPS}, mqa_attn={mqa})")
    os.environ["DSV4_SGL_MQA_ATTN"] = mqa
    cache = DynamicCache(config=cfg)
    _run(layer, cfg, rotary, cache, PROMPT, 0)
    torch.tpu.synchronize()
    patches.SECT.clear()
    for step in range(STEPS):
        _run(layer, cfg, rotary, cache, 1, PROMPT + step)
        torch.tpu.synchronize()
    if not patches.SECT:
        print("  no sections recorded (DSV4_SGL_SECT off?)")
        return
    total = 0.0
    for name, secs in patches.SECT.items():
        ms = 1000.0 * secs / STEPS
        total += ms
        print(f"  {name:12s} {ms:7.3f} ms")
    print(f"  {'total':12s} {total:7.3f} ms")
    patches.SECT.clear()


def _ab(layer, cfg, rotary, idx, env, ref="0", new="1", steps=1):
    """Same decode steps through both implementations of one attention stage;
    the caches are rebuilt from the same prompt, and the native matmul path is
    bit-exact, so any difference is the stage's own rounding."""
    print(f"layer {idx} A/B {env} {ref}->{new} ({steps} steps)")
    outs = {}
    for tag in (ref, new):
        os.environ[env] = tag
        os.environ["DSV4_SGL_MQA_ATTN"] = os.environ.get("DSV4_SGL_MQA_ATTN", "1")
        cache = DynamicCache(config=cfg)
        _run(layer, cfg, rotary, cache, PROMPT, 0)
        for i in range(steps):
            outs[tag] = _run(layer, cfg, rotary, cache, 1, PROMPT + i)
        torch.tpu.synchronize()
    a = outs[ref].reshape(-1).float()
    b = outs[new].reshape(-1).float()
    cos = torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
    rel = (a - b).pow(2).sum().sqrt().item() / (a.pow(2).sum().sqrt().item() or 1.0)
    print(f"  cos {cos:.7f}  rel {rel:.2e}  maxabs {(a - b).abs().max().item():.2e}")


def main():
    patches.apply()
    tp.apply()
    args = [int(a) for a in sys.argv[1:]] or [3]
    cfg = DeepseekV4Config.from_pretrained(CKPT)
    # Same as the adapter: without "eager" the mask helper returns None.
    cfg._attn_implementation_internal = "eager"
    ck = checkpoint.Checkpoint(CKPT)
    rotary = hf.DeepseekV4RotaryEmbedding(cfg).eval()
    for idx in args:
        layer = _build_layer(cfg, ck, idx)
        _ab(layer, cfg, rotary, idx, "DSV4_SGL_MQA_ATTN")
        # Multi-step so a forced early hand-back (DSV4_SGL_MQA_OP_MAX) crosses
        # the flip and exercises the reference-cache rebuild.
        _ab(layer, cfg, rotary, idx, "DSV4_SGL_MQA_OP", steps=STEPS)
        # 1 = full indexer, 0 = causal bias (the new default).
        _ab(layer, cfg, rotary, idx, "DSV4_SGL_INDEXER_FULL", ref="1", new="0")
        _profile(layer, cfg, rotary, idx, "1")
        del layer
    return 0


if __name__ == "__main__":
    sys.exit(main())
