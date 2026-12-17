"""Layer-level A/B of the fp8 shared-expert op (`DSV4_SGL_SHARED_OP`).

Runs the patched MoE block of one real layer with the shared expert on the
bf16 three-linear path and on `my_ops.mlp_w8a8`, decode (1 token) and prefill
(8 tokens) shapes, plus the x_q=None fallback. Prints cos/rel of the whole MoE
output.

    USE_PPL=1 python3 unittest/ab_shared_op.py [layer ...]
"""
import os
import sys

import torch
import torch.nn.functional as F
import torch_tpu  # noqa: F401
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf
from transformers.models.deepseek_v4.configuration_deepseek_v4 import (
    DeepseekV4Config,
)

sys.path.insert(0, "/workspace/sglang/test/manual/tpu")
import dsv4_tpu.patches as patches  # noqa: E402
import dsv4_tpu.tp as tp  # noqa: E402
from dsv4_tpu import checkpoint, loader  # noqa: E402

CKPT = "/data/models/DeepSeek-V4-Flash-FP8"
DEV = "tpu:0"
LAYERS = [int(a) for a in sys.argv[1:]] or [0, 3, 12]


def main():
    patches.apply()
    tp.apply()
    cfg = DeepseekV4Config.from_pretrained(CKPT)
    ck = checkpoint.Checkpoint(CKPT)
    torch.manual_seed(0)
    for idx in LAYERS:
        layer = hf.DeepseekV4DecoderLayer(cfg, idx).eval().to(torch.bfloat16)
        tp.load_layer(ck, layer, idx, cfg, 0, 8)
        tp.shard_layer(layer, cfg, 0, 8)
        loader.upload(layer, DEV)
        for n in (1, 8):
            x = patches._stage(torch.randn(1, n, cfg.hidden_size, dtype=torch.bfloat16), DEV)
            flat = x.view(-1, cfg.hidden_size)
            xq, xs = torch.ops.my_ops.fp8_quant(flat, -1, tp.QUANT_BLOCK, None, None)
            ids = torch.zeros(1, n, dtype=torch.int64, device=DEV)
            for mode, q in (("x_q", (xq, xs)), ("quant", (None, None))):
                os.environ["DSV4_SGL_SHARED_OP"] = "0"
                ref = tp._moe_forward(layer.mlp, x, input_ids=ids, x_q=q[0], x_s=q[1]).float().cpu()
                os.environ["DSV4_SGL_SHARED_OP"] = "1"
                got = tp._moe_forward(layer.mlp, x, input_ids=ids, x_q=q[0], x_s=q[1]).float().cpu()
                torch.tpu.synchronize()
                cos = F.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
                rel = (got - ref).norm().item() / ref.norm().item()
                print(f"layer {idx:2d} n={n} {mode:5s}: cos {cos:.6f} rel {rel:.4f}", flush=True)


if __name__ == "__main__":
    main()
