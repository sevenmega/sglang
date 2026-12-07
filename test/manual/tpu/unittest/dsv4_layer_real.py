"""Compare one real checkpoint layer on CPU and on the board.

Usage: python dsv4_layer_real.py [layer_idx]
Layer 0 is hash-MoE + sliding, 2 is hash-MoE + CSA (indexer), 3 is top-k MoE + HCA.
"""
import copy
import sys
import time

import torch
import torch_tpu  # noqa

from dsv4_tpu import checkpoint, loader, patches, retain

patches.apply()
from transformers import DeepseekV4Config
from transformers.cache_utils import DynamicCache
from transformers.masking_utils import create_sliding_window_causal_mask
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf

CKPT = "/data/models/DeepSeek-V4-Flash-FP8"
DEV = "tpu:0"
cfg = DeepseekV4Config.from_pretrained(CKPT)
cfg._attn_implementation_internal = "eager"

SEQ = 16
IDS = torch.arange(1, SEQ + 1).reshape(1, SEQ)


def build(layer_idx, ck):
    torch.manual_seed(0)
    layer = hf.DeepseekV4DecoderLayer(cfg, layer_idx).eval().bfloat16()
    tic = time.perf_counter()
    checkpoint.load_layer(ck, layer, layer_idx)
    n = sum(p.numel() for p in layer.parameters()) / 1e9
    print(f"loaded layer {layer_idx} in {time.perf_counter() - tic:.1f}s ({n:.2f}B params)",
          flush=True)
    return layer


def inputs():
    pos = torch.arange(SEQ).unsqueeze(0)
    mask = create_sliding_window_causal_mask(
        config=cfg, inputs_embeds=torch.zeros(1, SEQ, cfg.hidden_size), attention_mask=None,
        past_key_values=DynamicCache(config=cfg), position_ids=pos,
    )
    return pos, mask


_PE = {}


def rotary(seq):
    if "pe" not in _PE:
        emb = hf.DeepseekV4RotaryEmbedding(cfg).eval()
        pos = torch.arange(seq).unsqueeze(0)
        x = torch.zeros(1, seq, cfg.hidden_size, dtype=torch.bfloat16)
        _PE["pe"] = {k: emb(x, position_ids=pos, layer_type=k) for k in ("main", "compress")}
    return _PE["pe"]


def run(layer, hidden, device):
    pos, mask = inputs()
    pe = dict(rotary(SEQ))
    stage = (lambda t: t) if device == "cpu" else (lambda t: patches._stage(t, device))
    pos, mask = stage(pos), stage(mask)
    pe = {k: (stage(c), stage(s)) for k, (c, s) in pe.items()}
    with torch.no_grad(), retain.Guard():
        out = layer(stage(hidden), attention_mask=mask, position_embeddings=pe,
                    position_ids=pos, past_key_values=DynamicCache(config=cfg),
                    input_ids=stage(IDS))
    if device != "cpu":
        torch.tpu.synchronize()
    return out.float().cpu()


def main():
    layer_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    ck = checkpoint.Checkpoint(CKPT)
    layer = build(layer_idx, ck)
    torch.manual_seed(7)
    hidden = (torch.randn(1, SEQ, cfg.hc_mult, cfg.hidden_size) * 0.1).bfloat16()

    cpu_out = run(layer, hidden, "cpu")
    tpu_layer = copy.deepcopy(layer)
    torch.tpu.set_device(0)
    loader.upload(tpu_layer, DEV)
    del layer
    for r in range(3):
        tpu_out = run(tpu_layer, hidden, DEV)
        cos = torch.nn.functional.cosine_similarity(cpu_out.flatten(), tpu_out.flatten(), dim=0).item()
        rel = ((cpu_out - tpu_out).abs().max() / cpu_out.abs().max()).item()
        print(f"layer {layer_idx} run {r} cos={cos:.6f} maxdiff={rel:.3e} (rel) "
              f"nan={tpu_out.isnan().any().item()} |ref|max={cpu_out.abs().max().item():.4g}",
              flush=True)
    assert cos > 0.99, f"layer {layer_idx} diverged (cos {cos:.4f})"
    print("PASS")


if __name__ == "__main__":
    main()
