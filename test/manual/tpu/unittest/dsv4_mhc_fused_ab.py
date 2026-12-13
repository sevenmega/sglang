"""A/B the mHC block against the fused kernel on one real decoder layer.

The fusion routes both hyper-connection blocks through
`my_ops.mhc_pre_with_norm`, which also folds in the sublayer's weighted RMSNorm.
This script loads layer 2 (hash-MoE + CSA) and layer 3 (top-k MoE + HCA) from
the checkpoint at world size 1, then compares

  * post / comb / the normed layer input, block level, and
  * the whole decoder layer's output, fused path vs the op-chain path.

    USE_PPL=1 DSV4_SGL_FUSED_MOE=0 python3 unittest/dsv4_mhc_fused_ab.py

`DSV4_SGL_FUSED_MOE=0` matters here: this runs the single-device reference MoE
block, which reads the bf16 expert tensors that the fused loader replaces with
fp8 ones.
"""

import os
import sys

import torch
import torch_tpu  # noqa: F401  registers the tpu device with torch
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
LAYERS = (2, 3)


def _cmp(name, a, b):
    a = a.reshape(-1).float()
    b = b.reshape(-1).float()
    num = (a - b).pow(2).sum().sqrt().item()
    den = a.pow(2).sum().sqrt().item() or 1.0
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    print(
        f"  {name:22s} cos {cos:.6f}  rel {num / den:.2e}  "
        f"maxabs {(a - b).abs().max().item():.2e}  |ref| {den:.3g}"
    )
    return cos


def _build_layer(cfg, ck, idx):
    layer = hf.DeepseekV4DecoderLayer(cfg, idx).eval().to(torch.bfloat16)
    tp.load_layer(ck, layer, idx, cfg, 0, 1)
    tp.shard_layer(layer, cfg, 0, 1)
    loader.upload(layer, DEV)
    return layer


def _block_check(layer, cfg, idx):
    print(f"layer {idx} mHC block")
    torch.manual_seed(idx)
    streams = torch.randn(2, 3, cfg.hc_mult, cfg.hidden_size, dtype=torch.bfloat16)
    streams = streams.to(DEV)

    worst = 1.0
    for hc_name, norm_name in (
        ("attn_hc", "input_layernorm"),
        ("ffn_hc", "post_attention_layernorm"),
    ):
        hc = getattr(layer, hc_name)
        norm = getattr(layer, norm_name)
        post_ref, comb_ref, collapsed = hc(streams)
        layer_ref = norm(collapsed)
        torch.tpu.synchronize()

        os.environ["DSV4_SGL_FUSED_MHC"] = "1"
        post, comb, fused, q, s = patches._mhc_pre_norm(hc, streams, norm)
        torch.tpu.synchronize()

        worst = min(
            worst,
            _cmp(f"{hc_name}.post", post_ref, post),
            _cmp(f"{hc_name}.comb", comb_ref, comb),
            _cmp(f"{hc_name}.layer", layer_ref, fused),
        )
        # The MoE consumes this quantized copy instead of the bf16 layer, so it
        # has to be the plain per-128-block activation quant of that tensor.
        q_ref, s_ref = torch.ops.my_ops.fp8_quant(layer_ref, -1, 128, None, None)
        worst = min(
            worst,
            _cmp(f"{hc_name}.layer_q", q_ref, q),
            _cmp(f"{hc_name}.layer_s", s_ref, s),
        )
    return worst


def _layer_check(layer, cfg, idx, rotary):
    print(f"layer {idx} whole decoder layer")
    torch.manual_seed(100 + idx)
    seq = 5
    streams = torch.randn(1, seq, cfg.hc_mult, cfg.hidden_size, dtype=torch.bfloat16)
    streams = patches._stage(streams, DEV)
    ids = torch.randint(0, cfg.vocab_size, (1, seq), device=DEV)
    pos = patches._stage(torch.arange(seq).unsqueeze(0), DEV)
    pe = {
        k: rotary(streams, position_ids=pos, layer_type=k)
        for k in ("main", "compress")
    }
    upper = torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)
    mask = torch.zeros(1, 1, seq, seq, dtype=torch.bfloat16)
    mask = torch.where(upper, torch.full_like(mask, float("-inf")), mask)
    mask = patches._stage(mask, DEV)

    outs = {}
    for tag in ("0", "1"):
        os.environ["DSV4_SGL_FUSED_MHC"] = tag
        cache = DynamicCache(config=cfg)
        outs[tag] = layer(
            streams,
            input_ids=ids,
            position_embeddings=pe,
            position_ids=pos,
            attention_mask=mask,
            past_key_values=cache,
        )
        torch.tpu.synchronize()
    return _cmp("layer out", outs["0"], outs["1"])


def main():
    patches.apply()
    # The my_ops namespace is populated when the device backend loads, which
    # happens on the first device allocation (i.e. inside _build_layer).
    cfg = DeepseekV4Config.from_pretrained(CKPT)
    ck = checkpoint.Checkpoint(CKPT)
    rotary = hf.DeepseekV4RotaryEmbedding(cfg).eval()
    worst = 1.0
    for idx in LAYERS:
        layer = _build_layer(cfg, ck, idx)
        torch.ops.my_ops.mhc_pre_with_norm  # fail early if the op is missing
        worst = min(worst, _block_check(layer, cfg, idx))
        worst = min(worst, _layer_check(layer, cfg, idx, rotary))
        del layer
    print("worst cos:", worst)
    return 0 if worst > 0.999 else 1


if __name__ == "__main__":
    sys.exit(main())
