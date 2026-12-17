"""`my_ops.mlp_w8a8` on the shared-expert shape across batch sizes.

Decode (batch 1) takes the middle_w-split decode kernel; larger batches take
the batch-split kernels. Check both are correct and time them against the
bf16 three-linear path the model uses today.

    USE_PPL=1 python3 unittest/probe_shared_batch.py
"""
import time

import torch
import torch.nn.functional as F
import torch_tpu  # noqa: F401

DEV = "tpu:0"
H, M, B, LIMIT = 4096, 256, 128, 10.0


def deq_w(w, s):
    return w.float() * s.float().repeat_interleave(B, 0).repeat_interleave(B, 1)


def deq_act(q, s):
    return q.float() * s.float().repeat_interleave(B, 1)


def main():
    torch.manual_seed(0)
    wg = (torch.randn(H, M) * 0.05).to(torch.float8_e4m3fn)
    wu = (torch.randn(H, M) * 0.05).to(torch.float8_e4m3fn)
    wd = (torch.randn(M, H) * 0.05).to(torch.float8_e4m3fn)
    sg = torch.rand(H // B, M // B) * 0.01 + 0.005
    su = torch.rand(H // B, M // B) * 0.01 + 0.005
    sd = torch.rand(M // B, H // B) * 0.01 + 0.005
    wg_d, wu_d, wd_d = deq_w(wg, sg), deq_w(wu, su), deq_w(wd, sd)
    wg, wu, wd = wg.to(DEV), wu.to(DEV), wd.to(DEV)
    sg, su, sd = sg.to(DEV), su.to(DEV), sd.to(DEV)

    for batch in (1, 2, 4, 8, 44, 512):
        x = torch.randn(batch, H, dtype=torch.bfloat16)
        flat = x.to(DEV)
        xq, xs = torch.ops.my_ops.fp8_quant(flat, -1, B, None, None)
        out = torch.empty(batch, H, dtype=torch.bfloat16, device=DEV)

        def fused():
            torch.ops.my_ops.mlp_w8a8(out, xq, xs, wg, wu, wd, sg, su, sd, B, LIMIT)
            return out

        # reference on the quantized activation, matching the kernel's math
        xd = deq_act(xq.cpu(), xs.cpu())
        g = xd @ wg_d
        u = xd @ wu_d
        g = g.clamp(max=LIMIT)
        u = u.clamp(min=-LIMIT, max=LIMIT)
        ref = (F.silu(g) * u) @ wd_d

        got = fused().float().cpu()
        torch.tpu.synchronize()
        cos = F.cosine_similarity(got.flatten(), ref.flatten(), dim=0).item()
        rel = (got - ref).norm().item() / ref.norm().item()

        # bf16 three-linear path, same weights dequantized
        wgb = wg_d.to(torch.bfloat16).t().contiguous().to(DEV)
        wub = wu_d.to(torch.bfloat16).t().contiguous().to(DEV)
        wdb = wd_d.to(torch.bfloat16).t().contiguous().to(DEV)

        def bf16():
            gb = F.linear(flat, wgb).clamp(max=LIMIT)
            ub = F.linear(flat, wub).clamp(min=-LIMIT, max=LIMIT)
            return F.linear(F.silu(gb) * ub, wdb)

        def timeit(fn, iters=20):
            fn()
            torch.tpu.synchronize()
            t = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.tpu.synchronize()
            return (time.perf_counter() - t) / iters * 1000

        tf, tb = timeit(fused), timeit(bf16)
        print(f"batch {batch:4d}: cos {cos:.6f} rel {rel:.4f}  "
              f"mlp_w8a8 {tf:.3f} ms  bf16 {tb:.3f} ms  ({tb / tf:.2f}x)", flush=True)


if __name__ == "__main__":
    main()
