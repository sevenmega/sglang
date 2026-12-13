"""A/B this rank's routed experts: fused w8a8 EP kernel vs the bf16 loop.

Loads one decoder layer cut to one rank of TP=8 (32 of 256 experts), builds the
same 32 experts twice -- fp8 as the checkpoint stores them, and bf16 after
block dequantization -- then routes the same tokens through
`my_ops.fused_moe_w8a8_ep` and the reference per-expert loop.

    USE_PPL=1 python3 unittest/dsv4_moe_fused_ab.py [layer...]
"""

import sys
import time

import torch
import torch_tpu  # noqa: F401  registers the tpu device with torch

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
WORLD = 8
LAYERS = (3,)


def _cmp(name, a, b):
    a = a.reshape(-1).float()
    b = b.reshape(-1).float()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    rel = (a - b).pow(2).sum().sqrt().item() / (a.pow(2).sum().sqrt().item() or 1.0)
    print(f"  {name:20s} cos {cos:.7f}  rel {rel:.2e}  maxabs {(a - b).abs().max().item():.2e}")
    return cos


def _build_layer(cfg, ck, idx):
    layer = hf.DeepseekV4DecoderLayer(cfg, idx).eval().to(torch.bfloat16)
    tp.load_layer(ck, layer, idx, cfg, 0, WORLD)
    tp.shard_layer(layer, cfg, 0, WORLD)
    loader.upload(layer, DEV)
    return layer


def _bf16_experts(ck, exp, idx):
    """The same local experts in bf16, as the reference path wants them."""
    base = int(exp.expert_ids[0])
    per = exp.gate_w.shape[0]
    n_all = 256
    exp.gate_up_proj.data = torch.empty(
        per, 2 * exp.gate_w.shape[2], exp.gate_w.shape[1], dtype=torch.bfloat16
    )
    exp.down_proj.data = torch.empty(
        per, exp.down_w.shape[2], exp.down_w.shape[1], dtype=torch.bfloat16
    )
    for local in range(per):
        e = base + local
        w1 = ck.weight(f"layers.{idx}.ffn.experts.{e}.w1.weight")
        w3 = ck.weight(f"layers.{idx}.ffn.experts.{e}.w3.weight")
        exp.gate_up_proj.data[local] = torch.cat([w1, w3], dim=0)
        exp.down_proj.data[local] = ck.weight(f"layers.{idx}.ffn.experts.{e}.w2.weight")
    loader.upload(exp, DEV)


def _route(n_tokens, topk, n_experts, seed):
    g = torch.Generator().manual_seed(seed)
    idx = torch.rand(n_tokens, n_experts, generator=g).argsort(dim=1)[:, :topk]
    idx = idx.to(torch.int64).to(DEV)
    wts = torch.rand(n_tokens, topk, generator=g).to(torch.bfloat16).to(DEV)
    return idx, wts


def _time(fn, iters=5):
    fn()
    torch.tpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.tpu.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def main():
    patches.apply()
    tp.apply()
    args = [int(a) for a in sys.argv[1:]] or list(LAYERS)
    cfg = DeepseekV4Config.from_pretrained(CKPT)
    cfg._attn_implementation_internal = "eager"
    ck = checkpoint.Checkpoint(CKPT)
    worst = 1.0
    for idx in args:
        layer = _build_layer(cfg, ck, idx)
        exp = layer.mlp.experts
        print(f"layer {idx}  local experts {tuple(exp.gate_w.shape)} fp8")
        _bf16_experts(ck, exp, idx)
        for n_tokens in (1, 8):
            torch.manual_seed(idx * 100 + n_tokens)
            x = torch.randn(n_tokens, cfg.hidden_size, dtype=torch.bfloat16).to(DEV)
            idx_t, wts_t = _route(n_tokens, cfg.num_experts_per_tok, 256, idx * 7 + n_tokens)
            exp._fp8_ep = True
            x_q, x_s = torch.ops.my_ops.fp8_quant(x, -1, tp.QUANT_BLOCK, None, None)
            out = tp._experts_forward_fp8(exp, x, idx_t, wts_t, x_q, x_s)
            exp._fp8_ep = False
            ref = exp(x, idx_t, wts_t)
            torch.tpu.synchronize()
            worst = min(worst, _cmp(f"n={n_tokens} fused", ref, out))
            exp._fp8_ep = True
            t_f = _time(lambda: tp._experts_forward_fp8(exp, x, idx_t, wts_t, x_q, x_s))
            exp._fp8_ep = False
            t_r = _time(lambda: exp(x, idx_t, wts_t))
            print(f"  n={n_tokens} fused {t_f:7.3f} ms   bf16 loop {t_r:7.3f} ms")
        del layer
    print("worst cos:", worst)
    return 0 if worst > 0.99 else 1


if __name__ == "__main__":
    sys.exit(main())
