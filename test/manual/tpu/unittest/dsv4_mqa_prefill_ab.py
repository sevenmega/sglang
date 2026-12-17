"""Device A/B of my_ops.dsv4_mqa_prefill against the stage2 torch golden.

The ppl_operator stage2 test (`deepseekv4_mqa_prefill_stage2_test.py`) validates
the kernel on cmodel only. Cmodel passes say nothing about the device run: a
check_mem failure returns before the launch and the op is a silent no-op (the
fused_moe_mlp_w8a8_ep trap). This ports the same inputs and the same golden to
the board through the torch_tpu wrapper, for both extra-tier flavors:

    USE_PPL=1 python3 unittest/dsv4_mqa_prefill_ab.py [seqlen] [heads]
"""

import importlib.util
import sys
import time

import torch
import torch_tpu  # noqa: F401

STAGE2 = ("/workspace/ppl_operator/cpp/llm/deepseekv4_mqa_prefill/"
          "deepseekv4_mqa_prefill_stage2_test.py")

spec = importlib.util.spec_from_file_location("stage2", STAGE2)
stage2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage2)

DEV = "tpu:0"
SEQ = int(sys.argv[1]) if len(sys.argv) > 1 else 256
HEADS = int(sys.argv[2]) if len(sys.argv) > 2 else 8


def run_case(flavor, seqlen, heads):
    c = stage2.build_inputs(1, seqlen, heads, flavor, 42)
    out_ref, cache_ref = stage2.golden_ref(c)

    kv_cache = c["kv_cache"].to(torch.bfloat16).to(DEV)
    q = c["q"].to(DEV)
    kv = c["kv"].to(torch.bfloat16).to(DEV)
    cos_k = c["cos_k"].to(DEV)
    sin_k = c["sin_k"].to(DEV)
    il = torch.tensor([seqlen], dtype=torch.int32, device=DEV)
    cl = torch.tensor([0], dtype=torch.int32, device=DEV)
    save = c["save_slots"].to(DEV)
    bt = c["bt"].to(DEV)
    sink = c["sink"].to(DEV)
    e_idx = c["e_idx"].to(DEV)
    e_lens = c["e_lens"].to(DEV)
    e_cache = c["extra_cache"].to(torch.bfloat16).to(DEV)

    out, _, _ = torch.ops.my_ops.dsv4_mqa_prefill(
        q, kv, cos_k, sin_k, il, cl, save, bt, kv_cache, sink,
        e_idx, e_lens, e_cache, 128, c["e_idx"].shape[1], 512 ** -0.5,
    )
    torch.tpu.synchronize()

    ok, det = stage2._compare("out", out.float().cpu(), out_ref)
    ok2, det2 = stage2._compare("cache", kv_cache.float().cpu(), cache_ref)
    print(f"  {flavor} s{seqlen} h{heads}: {det} | {det2}")

    reps = 20
    t0 = time.perf_counter()
    for _ in range(reps):
        out, _, _ = torch.ops.my_ops.dsv4_mqa_prefill(
            q, kv, cos_k, sin_k, il, cl, save, bt, kv_cache, sink,
            e_idx, e_lens, e_cache, 128, c["e_idx"].shape[1], 512 ** -0.5,
        )
    torch.tpu.synchronize()
    ms = (time.perf_counter() - t0) / reps * 1000
    print(f"    kernel: {ms:.3f} ms/call", flush=True)
    return ok and ok2


def main():
    torch.manual_seed(0)
    worst = True
    for flavor in ("csa", "hca"):
        worst &= run_case(flavor, SEQ, HEADS)
    print("PASS" if worst else "FAIL")
    return 0 if worst else 1


if __name__ == "__main__":
    sys.exit(main())
