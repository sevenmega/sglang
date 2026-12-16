"""Cost of the DSV4 MoE router block, op group by op group.

`tp8_step_profile.py` attributes ~127 ms of a batch-1 step to `m.gate` (the HF
router), which is 12+ tiny launches per layer rather than math. This times each
group with a sync after it, on one real layer, at batch 1 and batch 8, so the
fusion target is chosen from measurements.

    USE_PPL=1 python3 unittest/bench_router.py [moe_layer] [hash_layer]
"""

import os
import sys
import time

import torch
import torch_tpu  # noqa: F401
from transformers.cache_utils import DynamicCache

sys.path.insert(0, "/workspace/sglang/test/manual/tpu")
import dsv4_tpu.patches as patches  # noqa: E402
import dsv4_tpu.tp as tp  # noqa: E402
from dsv4_tpu import checkpoint, loader, retain  # noqa: E402
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf  # noqa: E402
from transformers.models.deepseek_v4.configuration_deepseek_v4 import (  # noqa: E402
    DeepseekV4Config,
)
import torch.nn.functional as F  # noqa: E402

CKPT = "/data/models/DeepSeek-V4-Flash-FP8"
DEV = "tpu:0"
MOE_LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12
HASH_LAYER = int(sys.argv[2]) if len(sys.argv) > 2 else 0


def timing(fn, iters=20):
    fn()
    torch.tpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.tpu.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def bench_layer(ck, cfg, idx, batch):
    layer = hf.DeepseekV4DecoderLayer(cfg, idx).eval().to(torch.bfloat16)
    tp.load_layer(ck, layer, idx, cfg, 0, 8)
    tp.shard_layer(layer, cfg, 0, 8)
    loader.upload(layer, DEV)
    gate = layer.mlp.gate
    kind = "hash" if isinstance(gate, hf.DeepseekV4HashRouter) else "topk"

    torch.manual_seed(0)
    hs = patches._stage(torch.randn(batch, 1, cfg.hidden_size, dtype=torch.bfloat16), DEV)
    ids = torch.zeros(batch, 1, dtype=torch.int64, device=DEV)
    flat = hs.reshape(-1, gate.hidden_dim)
    logits = F.linear(flat, gate.weight)
    scores = patches._sqrt_softplus(logits)
    bias = getattr(gate, "e_score_correction_bias", None)
    sel = scores + bias if bias is not None else scores
    idxs = torch.topk(sel, gate.top_k, dim=-1, sorted=False).indices
    gathered = scores.gather(1, idxs)

    rows = [
        ("linear", lambda: F.linear(flat, gate.weight)),
        ("sqrt_softplus", lambda: patches._sqrt_softplus(logits)),
        ("clamp_min", lambda: torch.clamp_min(logits.float(), 0)),
        ("abs+exp", lambda: torch.exp(-logits.float().abs())),
        ("log1p", lambda: torch.log1p(torch.exp(-logits.float().abs()))),
        ("sqrt", lambda: torch.sqrt(torch.clamp_min(logits.float(), 0)),
         ),
        ("cast", lambda: logits.float()),
    ]
    if bias is not None:
        rows.append(("add bias", lambda: scores + bias))
    rows += [
        ("topk", lambda: torch.topk(sel, gate.top_k, dim=-1, sorted=False).indices),
        ("gather", lambda: scores.gather(1, idxs)),
        ("sum", lambda: gathered.sum(dim=-1, keepdim=True)),
        ("div", lambda: gathered / (gathered.sum(dim=-1, keepdim=True) + 1e-20)),
        ("mul scale", lambda: gathered * gate.routed_scaling_factor),
    ]

    def full():
        _, w, i = gate(hs, ids) if kind == "hash" else gate(hs)
        return w, i

    def routed():
        return patches._router_forward(gate, hs, ids)

    # The model runs under `retain.Guard`, whose dispatch mode costs per op.
    # Time the same calls guarded to see what the profile's `m.gate` is made of.
    def guarded(fn):
        def run():
            with retain.Guard():
                return fn()
        return run

    def mlp(hidden):
        return layer.mlp(hidden)

    print(f"layer {idx} ({kind}), batch {batch}")
    total = 0.0
    for name, fn in rows:
        ms = timing(fn)
        if name not in ("whole gate.forward", "patched _router_forward"):
            total += ms
        print(f"  {name:24s} {ms:7.3f} ms", flush=True)
    print(f"  {'sum of groups':24s} {total:7.3f} ms", flush=True)
    for name, fn in (("gate.forward", full), ("patched router", routed),
                     ("mlp", lambda: mlp(hs))):
        print(f"  {name:24s} {timing(fn):7.3f} ms   guarded "
              f"{timing(guarded(fn)):7.3f} ms", flush=True)


def main():
    patches.apply()
    tp.apply()
    cfg = DeepseekV4Config.from_pretrained(CKPT)
    cfg._attn_implementation_internal = "eager"
    ck = checkpoint.Checkpoint(CKPT)
    for batch in (1, 8):
        bench_layer(ck, cfg, MOE_LAYER, batch)
    bench_layer(ck, cfg, HASH_LAYER, 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
