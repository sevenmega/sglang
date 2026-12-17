"""Shared-expert decode cost with per-layer weights (cold-L2, like a real step).

The single-weight probe reuses the same 6 MB of weights 50 times, so they sit
in L2; a real step touches 43 different layers' weights. This cycles 43 sets
of bf16 weights through the current 3-linear path and 43 sets of fp8 weights
through `my_ops.mlp_w8a8`, plus a raw bandwidth check.

    USE_PPL=1 python3 unittest/probe_shared_expert.py
"""
import sys
import time

import torch
import torch_tpu  # noqa: F401

sys.path.insert(0, "/workspace/sglang/test/manual/tpu")
import dsv4_tpu.patches as patches  # noqa: E402

DEV = "tpu:0"
H, M, B = 4096, 256, 128
LIMIT = 10.0
N = 43


def main():
    torch.manual_seed(0)
    # Raw bandwidth: copy a 256 MB buffer
    big = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device=DEV)
    dst = torch.empty_like(big)
    for _ in range(2):
        dst.copy_(big)
    torch.tpu.synchronize()
    t = time.perf_counter()
    for _ in range(5):
        dst.copy_(big)
    torch.tpu.synchronize()
    dt = (time.perf_counter() - t) / 5
    print(f"copy 256MB: {dt*1000:.1f} ms -> {2*256/1024/dt:.1f} GB/s (read+write)")

    wg_b = [torch.randn(M, H, dtype=torch.bfloat16, device=DEV) * 0.02 for _ in range(N)]
    wu_b = [torch.randn(M, H, dtype=torch.bfloat16, device=DEV) * 0.02 for _ in range(N)]
    wd_b = [torch.randn(H, M, dtype=torch.bfloat16, device=DEV) * 0.02 for _ in range(N)]

    wg = [torch.randn(H, M, device=DEV).to(torch.float8_e4m3fn) for _ in range(N)]
    wu = [torch.randn(H, M, device=DEV).to(torch.float8_e4m3fn) for _ in range(N)]
    wd = [torch.randn(M, H, device=DEV).to(torch.float8_e4m3fn) for _ in range(N)]
    sg = [torch.rand(H // B, M // B, device=DEV) * 0.01 + 0.001 for _ in range(N)]
    su = [torch.rand(H // B, M // B, device=DEV) * 0.01 + 0.001 for _ in range(N)]
    sd = [torch.rand(M // B, H // B, device=DEV) * 0.01 + 0.001 for _ in range(N)]

    xb = torch.randn(1, H, dtype=torch.bfloat16, device=DEV)
    xq = torch.randn(1, H, device=DEV).to(torch.float8_e4m3fn)
    xs = torch.rand(1, H // B, device=DEV) * 0.01 + 0.001
    out = torch.empty(1, H, dtype=torch.bfloat16, device=DEV)

    def shared_bf16(i):
        g = torch.nn.functional.linear(xb, wg_b[i]).clamp(max=LIMIT)
        u = torch.nn.functional.linear(xb, wu_b[i]).clamp(min=-LIMIT, max=LIMIT)
        return torch.nn.functional.linear(torch.nn.functional.silu(g) * u, wd_b[i])

    def fused(i):
        torch.ops.my_ops.mlp_w8a8(out, xq, xs, wg[i], wu[i], wd[i],
                                  sg[i], su[i], sd[i], B, LIMIT)

    for name, fn in (("bf16 3-linear", shared_bf16), ("mlp_w8a8", fused)):
        for i in range(N):
            fn(i)
        torch.tpu.synchronize()
        t = time.perf_counter()
        for _ in range(5):
            for i in range(N):
                fn(i)
        torch.tpu.synchronize()
        print(f"{name}: {(time.perf_counter()-t)/5/N*1000:.3f} ms/layer "
              f"({(time.perf_counter()-t)/5*1000:.1f} ms/step of 43)")


if __name__ == "__main__":
    main()
