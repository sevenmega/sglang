"""Which router is right: the device torch chain or the fused op?

The A/B showed the two pick different experts in ~every row, which is too
large to be bf16 rounding. This dumps one layer's router logits to the host and
recomputes the selection there, then reports the reference rank of every id
each path picked. Whoever agrees with the CPU reference is the correct one.

    USE_PPL=1 python3 unittest/probe_router_op.py [layer]
"""

import os
import sys

import torch
import torch_tpu  # noqa: F401
import torch.nn.functional as F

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
LAYER = int(sys.argv[1]) if len(sys.argv) > 1 else 12


def cpu_router(logits_bf16, bias_fp32, k, scale):
    act = torch.sqrt(F.softplus(logits_bf16.float())).to(torch.bfloat16).float()
    sel = act + bias_fp32
    ids = torch.topk(sel, k, dim=-1).indices
    w = act.gather(1, ids)
    w = w / (w.sum(dim=-1, keepdim=True) + 1e-20) * scale
    return ids, w, act, sel


def ranks_of(sel_row, ids_row):
    order = torch.argsort(sel_row, descending=True)
    pos = torch.empty_like(order)
    pos[order] = torch.arange(order.numel())
    return [int(pos[i]) + 1 for i in ids_row.tolist()]


def main():
    patches.apply()
    tp.apply()
    cfg = DeepseekV4Config.from_pretrained(CKPT)
    cfg._attn_implementation_internal = "eager"
    ck = checkpoint.Checkpoint(CKPT)
    layer = hf.DeepseekV4DecoderLayer(cfg, LAYER).eval().to(torch.bfloat16)
    tp.load_layer(ck, layer, LAYER, cfg, 0, 8)
    tp.shard_layer(layer, cfg, 0, 8)
    loader.upload(layer, DEV)
    gate = layer.mlp.gate
    k = gate.top_k
    scale = gate.routed_scaling_factor
    print(f"layer {LAYER}: experts {gate.num_experts} k {k} scale {scale}")

    torch.manual_seed(0)
    hs = patches._stage(torch.randn(1, 1, gate.hidden_dim, dtype=torch.bfloat16), DEV)
    logits = F.linear(hs.reshape(-1, gate.hidden_dim), gate.weight)
    bias = gate.e_score_correction_bias

    os.environ["DSV4_SGL_ROUTER_OP"] = "0"
    _, w_ref, i_ref = patches._router_forward(gate, hs, None)
    os.environ["DSV4_SGL_ROUTER_OP"] = "1"
    _, w_op, i_op = patches._router_forward(gate, hs, None)
    torch.tpu.synchronize()

    ids_ref, w_ref_cpu, act, sel = cpu_router(logits.cpu(), bias.cpu(), k, scale)
    print("cpu top-k ids   ", ids_ref[0].tolist())
    print("device ref ids  ", i_ref.cpu()[0].tolist())
    print("fused op ids    ", i_op.cpu()[0].tolist())
    print("cpu weights     ", [round(v, 4) for v in w_ref_cpu[0].tolist()])
    print("device ref w    ", [round(v, 4) for v in w_ref.cpu().float()[0].tolist()])
    print("fused op w      ", [round(v, 4) for v in w_op.cpu().float()[0].tolist()])
    print("ranks of device ref picks", ranks_of(sel[0], i_ref.cpu()[0]))
    print("ranks of fused op picks  ", ranks_of(sel[0], i_op.cpu()[0]))
    print("ranks of cpu picks       ", ranks_of(sel[0], ids_ref[0]))
    print("act spread: max", round(act.max().item(), 4),
          "6th", round(torch.sort(act[0], descending=True).values[k - 1].item(), 4),
          "32nd", round(torch.sort(act[0], descending=True).values[31].item(), 4))

    # The op's own tests use k=8. Ask for 8 here: if the first k entries are the
    # true top-k, the k=6 path is what breaks.
    for kk in (8, 6):
        x = logits.reshape(1, 1, 1, gate.num_experts)
        idx = torch.empty(1, 1, 1, kk, dtype=torch.int32, device=DEV)
        wts = torch.empty(1, 1, 1, kk, dtype=torch.bfloat16, device=DEV)
        torch.ops.my_ops.route_tokens_to_experts_forward(
            x, bias.reshape(1, 1, 1, -1), idx, wts, kk, 64, 2)
        torch.tpu.synchronize()
        ids = idx.reshape(-1, kk).cpu()[0]
        w = wts.reshape(-1, kk).cpu().float()[0]
        print(f"op k={kk}: ids {ids.tolist()}")
        print(f"          ranks {ranks_of(sel[0], ids)}")
        print(f"          weights {[round(v, 4) for v in w.tolist()]}")
        print("          weights descending:",
              bool(torch.all(w[:-1] >= w[1:]).item()))
    os.environ.pop("DSV4_SGL_ROUTER_OP", None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
