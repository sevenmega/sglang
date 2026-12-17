"""What the guarded step's shared-expert / router / expert sections cost.

`bench_router.py` showed the retain.Guard dispatch mode costs ~0.4 ms per
router call. This loads one layer and times the shared expert (bf16 path vs
`my_ops.mlp_w8a8` on the checkpoint's fp8 weights), the router, the routed
experts and the fused qkv projection with and without the guard, so the
decode section numbers can be attributed.

    USE_PPL=1 python3 unittest/probe_layer_guard.py [layer]
"""
import sys
import time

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
from dsv4_tpu import checkpoint, loader, retain  # noqa: E402

CKPT = "/data/models/DeepSeek-V4-Flash-FP8"
DEV = "tpu:0"
LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
H, B, LIMIT = 4096, 128, 10.0


def timing(fn, iters=30):
    fn()
    torch.tpu.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.tpu.synchronize()
    return (time.perf_counter() - t) / iters * 1000


def guarded_timing(fn, iters=30):
    def run():
        with retain.Guard():
            return fn()
    return timing(run, iters)


def main():
    patches.apply()
    tp.apply()
    cfg = DeepseekV4Config.from_pretrained(CKPT)
    ck = checkpoint.Checkpoint(CKPT)
    layer = hf.DeepseekV4DecoderLayer(cfg, LAYER).eval().to(torch.bfloat16)
    tp.load_layer(ck, layer, LAYER, cfg, 0, 8)
    tp.shard_layer(layer, cfg, 0, 8)
    loader.upload(layer, DEV)

    sh = layer.mlp.shared_experts
    print("shared weights:", tuple(sh.gate_proj.weight.shape), sh.gate_proj.weight.dtype,
          tuple(sh.down_proj.weight.shape), "limit", sh.limit)
    x = patches._stage(torch.randn(1, 1, H, dtype=torch.bfloat16), DEV)
    flat = x.view(-1, H)

    def shared_bf16():
        g = F.linear(flat, sh.gate_proj.weight).clamp(max=sh.limit)
        u = F.linear(flat, sh.up_proj.weight).clamp(min=-sh.limit, max=sh.limit)
        return F.linear(sh.act_fn(g) * u, sh.down_proj.weight)

    p = f"layers.{LAYER}.ffn.shared_experts"
    rank, inter = 0, 2048 // 8
    w1, s1 = ck.raw(f"{p}.w1.weight"), ck.raw(f"{p}.w1.scale")
    w3, s3 = ck.raw(f"{p}.w3.weight"), ck.raw(f"{p}.w3.scale")
    w2, s2 = ck.raw(f"{p}.w2.weight"), ck.raw(f"{p}.w2.scale")
    w1, s1 = w1.T.contiguous(), s1.T.contiguous().float()
    w3, s3 = w3.T.contiguous(), s3.T.contiguous().float()
    w2, s2 = w2.T.contiguous(), s2.T.contiguous().float()
    gate_w = patches._stage(w1[:, rank * inter : (rank + 1) * inter].contiguous(), DEV)
    up_w = patches._stage(w3[:, rank * inter : (rank + 1) * inter].contiguous(), DEV)
    down_w = patches._stage(w2[rank * inter : (rank + 1) * inter, :].contiguous(), DEV)
    gate_s = patches._stage(s1[:, rank * inter // B : (rank + 1) * inter // B].contiguous(), DEV)
    up_s = patches._stage(s3[:, rank * inter // B : (rank + 1) * inter // B].contiguous(), DEV)
    down_s = patches._stage(s2[rank * inter // B : (rank + 1) * inter // B, :].contiguous(), DEV)
    print("fp8 shapes:", tuple(gate_w.shape), tuple(gate_s.shape),
          tuple(down_w.shape), tuple(down_s.shape))

    xq, xs = torch.ops.my_ops.fp8_quant(flat, -1, B, None, None)
    out = torch.empty(1, H, dtype=torch.bfloat16, device=DEV)

    def fused():
        torch.ops.my_ops.mlp_w8a8(out, xq, xs, gate_w, up_w, down_w,
                                  gate_s, up_s, down_s, B, LIMIT)
        return out

    ref = shared_bf16().float().cpu()
    got = fused().float().cpu()
    cos = F.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
    rel = (got - ref).norm().item() / ref.norm().item()
    print(f"fp8 vs bf16 shared: cos {cos:.6f} rel {rel:.4f}")

    for name, fn in (("shared bf16", shared_bf16), ("shared mlp_w8a8", fused)):
        print(f"  {name:20s} plain {timing(fn):.3f} ms  guarded {guarded_timing(fn):.3f} ms")

    gate = layer.mlp.gate
    print(f"  {'router':20s} plain {timing(lambda: patches._router_forward(gate, x)):.3f} ms"
          f"  guarded {guarded_timing(lambda: patches._router_forward(gate, x)):.3f} ms")

    logits, w, i = patches._router_forward(gate, x)
    print(f"  {'routed experts':20s} plain "
          f"{timing(lambda: layer.mlp.experts(flat, i, w, x_q=xq, x_s=xs)):.3f} ms"
          f"  guarded {guarded_timing(lambda: layer.mlp.experts(flat, i, w, x_q=xq, x_s=xs)):.3f} ms")


if __name__ == "__main__":
    main()
