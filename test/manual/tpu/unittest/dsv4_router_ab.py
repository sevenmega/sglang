"""A/B the fused router op against the per-op torch router.

Both compute the HF TopK/Hash router: sqrt-softplus scores, selection by
`scores + e_score_correction_bias`, weights gathered from the bias-free
scores, normalized and scaled. The op (`route_tokens_to_experts_forward`,
act_type 2) does it in one launch. Its sqrt-softplus runs in bf16 where the
torch path keeps fp32 until the final cast, so weights can differ by a few
bf16 ulps.

Reported per case: how many rows pick exactly the same expert set, the
weight difference, and the cost of each path.

    USE_PPL=1 python3 unittest/dsv4_router_ab.py [layer] [hash_layer]
"""

import os
import sys
import time

import torch
import torch_tpu  # noqa: F401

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
HASH_LAYER = int(sys.argv[2]) if len(sys.argv) > 2 else 0


def timing(fn, iters=20):
    fn()
    torch.tpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.tpu.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def _call(gate, hs, ids, fused):
    os.environ["DSV4_SGL_ROUTER_OP"] = "1" if fused else "0"
    _, w, i = patches._router_forward(gate, hs, ids)
    return w, i


def run_case(gate, n, input_ids=None):
    torch.manual_seed(n)
    hs = patches._stage(torch.randn(n, 1, gate.hidden_dim, dtype=torch.bfloat16), DEV)
    ids = (torch.zeros(n, 1, dtype=torch.int64, device=DEV) if input_ids is None
           else input_ids)
    w_ref, i_ref = _call(gate, hs, ids, fused=False)
    w_op, i_op = _call(gate, hs, ids, fused=True)
    torch.tpu.synchronize()
    i_ref_c, w_ref_c = i_ref.cpu(), w_ref.cpu().float()
    i_op_c, w_op_c = i_op.cpu(), w_op.cpu().float()

    same_sets = 0
    for r in range(n):
        if set(i_op_c[r].tolist()) == set(i_ref_c[r].tolist()):
            same_sets += 1
    # Compare weights aligned by expert id: the two paths may order the picks
    # differently inside a row.
    wdiff = 0.0
    for r in range(n):
        ref = {e: w_ref_c[r, j].item() for j, e in enumerate(i_ref_c[r].tolist())}
        for j, e in enumerate(i_op_c[r].tolist()):
            wdiff = max(wdiff, abs(ref.get(e, 0.0) - w_op_c[r, j].item()))
    # Id-independent check: if the sorted weight multisets agree, the picks are
    # the same experts and only the reported ids (or their order) differ.
    sort_diff = 0.0
    for r in range(n):
        a = torch.sort(w_ref_c[r]).values
        b = torch.sort(w_op_c[r]).values
        sort_diff = max(sort_diff, (a - b).abs().max().item())
    rel = wdiff / max(1e-9, w_ref_c.abs().max().item())
    t_torch = timing(lambda: _call(gate, hs, ids, fused=False))
    t_op = timing(lambda: _call(gate, hs, ids, fused=True))
    print(f"  n={n:3d}: same expert set {same_sets}/{n} rows, "
          f"max weight diff {wdiff:.4g} ({rel * 100:.2f}% of max), "
          f"sorted-weight diff {sort_diff:.4g}")
    print(f"         torch router {t_torch:6.3f} ms   fused op {t_op:6.3f} ms"
          f"   ({t_torch / t_op:4.1f}x)")
    if same_sets != n:
        r = 0
        print(f"         row0 ref ids {i_ref_c[r].tolist()}")
        print(f"         row0 op  ids {i_op_c[r].tolist()}")
        print(f"         row0 ref w {[round(v, 4) for v in w_ref_c[r].tolist()]}")
        print(f"         row0 op  w {[round(v, 4) for v in w_op_c[r].tolist()]}")
    return same_sets == n


def main():
    patches.apply()
    tp.apply()
    cfg = DeepseekV4Config.from_pretrained(CKPT)
    cfg._attn_implementation_internal = "eager"
    ck = checkpoint.Checkpoint(CKPT)
    ok = True
    for idx, kind, sizes in ((LAYER, "topk", (1, 8, 64, 200)),
                             (HASH_LAYER, "hash", (1, 8, 64))):
        layer = hf.DeepseekV4DecoderLayer(cfg, idx).eval().to(torch.bfloat16)
        tp.load_layer(ck, layer, idx, cfg, 0, 8)
        tp.shard_layer(layer, cfg, 0, 8)
        loader.upload(layer, DEV)
        gate = layer.mlp.gate
        print(f"layer {idx} ({kind}, experts {gate.num_experts}, k {gate.top_k})")
        for n in sizes:
            ids = None
            if kind == "hash":
                torch.manual_seed(n)
                ids = torch.randint(0, 1000, (n, 1), device=DEV)
            ok = run_case(gate, n, input_ids=ids) and ok
    os.environ.pop("DSV4_SGL_ROUTER_OP", None)
    print("PASS" if ok else "DIFFERS")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
