"""Probe `my_ops.mlp_w8a8` (fp8 fused gate/up/down MLP) at the shared-expert shape.

Checks: (a) sync overhead to calibrate the SECT numbers, (b) mlp_w8a8 against
a torch dequant reference at [1, 4096] x 256, (c) mlp_w8a8 vs the current
bf16 3-linear shared-expert path, timing both.

    USE_PPL=1 python3 unittest/probe_mlp_w8a8.py
"""
import sys
import time

import torch
import torch_tpu  # noqa: F401

sys.path.insert(0, "/workspace/sglang/test/manual/tpu")
import dsv4_tpu.patches as patches  # noqa: E402
from transformers.models.deepseek_v4 import modeling_deepseek_v4 as hf  # noqa: E402

DEV = "tpu:0"
H = 4096
M = 256
B = 128
LIMIT = 10.0


def _t():
    torch.tpu.synchronize()
    return time.perf_counter()


def quant_fp8(x):
    """Block-128 fp8 quant of x [n, k] fp32 (max-abs scale, e4m3)."""
    n, k = x.shape
    xb = x.view(n, k // B, B)
    s = xb.abs().amax(-1).clamp(min=1e-12) / 448.0
    q = (xb / s.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return q.view(n, k).contiguous(), s.contiguous()


def deq_fp8(q, s, transpose=False):
    """Dequantize fp8 weights [k, n] with scale [k/128, n/128] to fp32."""
    k, n = q.shape
    w = q.float() * s.repeat_interleave(B, 0).repeat_interleave(B, 1)
    return w


def deq_act(q, s):
    """Dequantize an activation [n, k] with per-128-block scale [n, k/128]."""
    return q.float() * s.repeat_interleave(B, dim=-1)


def main():
    torch.manual_seed(0)

    # (a) sync overhead
    a = torch.randn(64, 64, device=DEV)
    torch.tpu.synchronize()
    t = time.perf_counter()
    for _ in range(500):
        torch.tpu.synchronize()
    print(f"sync alone: {(time.perf_counter()-t)/500*1000:.3f} ms")
    t = time.perf_counter()
    for _ in range(500):
        b = a + a
        torch.tpu.synchronize()
    print(f"tiny op + sync: {(time.perf_counter()-t)/500*1000:.3f} ms")
    t = time.perf_counter()
    for _ in range(500):
        b = a + a
    torch.tpu.synchronize()
    print(f"tiny op async: {(time.perf_counter()-t)/500*1000:.3f} ms")

    # (b) mlp_w8a8 vs torch dequant reference
    wg = (torch.randn(H, M) * 0.05).to(torch.float8_e4m3fn).to(DEV)
    wu = (torch.randn(H, M) * 0.05).to(torch.float8_e4m3fn).to(DEV)
    wd = (torch.randn(M, H) * 0.05).to(torch.float8_e4m3fn).to(DEV)
    sg = (torch.rand(H // B, M // B) * 0.01 + 0.001).to(DEV)
    su = (torch.rand(H // B, M // B) * 0.01 + 0.001).to(DEV)
    sd = (torch.rand(M // B, H // B) * 0.01 + 0.001).to(DEV)

    x = torch.randn(1, H)
    xq_cpu, xs_cpu = quant_fp8(x)
    xq = xq_cpu.to(DEV)
    xs = xs_cpu.to(DEV)

    # torch reference on CPU
    wg_d = deq_fp8(wg.cpu(), sg.cpu())
    wu_d = deq_fp8(wu.cpu(), su.cpu())
    wd_d = deq_fp8(wd.cpu(), sd.cpu())
    xd = deq_act(xq_cpu, xs_cpu)
    gate = xd @ wg_d
    up = xd @ wu_d
    gate = gate.clamp(max=LIMIT)
    up = up.clamp(min=-LIMIT, max=LIMIT)
    act = torch.nn.functional.silu(gate) * up
    aq, as_ = quant_fp8(act)
    ad = deq_act(aq, as_)
    ref = ad @ wd_d

    out = torch.empty(1, H, dtype=torch.bfloat16, device=DEV)
    torch.ops.my_ops.mlp_w8a8(out, xq, xs, wg, wu, wd, sg, su, sd, B, LIMIT)
    torch.tpu.synchronize()
    got = out.float().cpu()
    cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
    rel = (got - ref).norm().item() / ref.norm().item()
    print(f"mlp_w8a8 vs ref: cos {cos:.6f} rel {rel:.4f} "
          f"got absmax {got.abs().max():.3f} ref absmax {ref.abs().max():.3f}")

    # (c) timing: fused op vs bf16 3-linear path
    wg_b = wg_d.t().contiguous().to(torch.bfloat16).to(DEV)
    wu_b = wu_d.t().contiguous().to(torch.bfloat16).to(DEV)
    wd_b = wd_d.t().contiguous().to(torch.bfloat16).to(DEV)
    xb = x.to(torch.bfloat16).to(DEV)

    for _ in range(3):
        torch.ops.my_ops.mlp_w8a8(out, xq, xs, wg, wu, wd, sg, su, sd, B, LIMIT)
    torch.tpu.synchronize()
    t = time.perf_counter()
    for _ in range(50):
        torch.ops.my_ops.mlp_w8a8(out, xq, xs, wg, wu, wd, sg, su, sd, B, LIMIT)
    torch.tpu.synchronize()
    print(f"mlp_w8a8: {(time.perf_counter()-t)/50*1000:.3f} ms/call")

    def shared_bf16():
        g = torch.nn.functional.linear(xb, wg_b).clamp(max=LIMIT)
        u = torch.nn.functional.linear(xb, wu_b).clamp(min=-LIMIT, max=LIMIT)
        return torch.nn.functional.linear(torch.nn.functional.silu(g) * u, wd_b)

    for _ in range(3):
        shared_bf16()
    torch.tpu.synchronize()
    t = time.perf_counter()
    for _ in range(50):
        shared_bf16()
    torch.tpu.synchronize()
    print(f"bf16 3-linear path: {(time.perf_counter()-t)/50*1000:.3f} ms/call")

    # sync-inflated per-call cost, as SECT measures it
    for name, fn in (("mlp_w8a8", lambda: torch.ops.my_ops.mlp_w8a8(
            out, xq, xs, wg, wu, wd, sg, su, sd, B, LIMIT)),
                     ("bf16 path", shared_bf16)):
        tot = 0.0
        for _ in range(50):
            t0 = _t()
            fn()
            tot += _t() - t0
        print(f"{name} (sync-inflated): {tot/50*1000:.3f} ms/call")


if __name__ == "__main__":
    main()
