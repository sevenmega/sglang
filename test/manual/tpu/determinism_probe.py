"""Bitwise repeatability of the ops the DSV4 TP path is built from.

    torchrun --nproc_per_node 8 test/manual/tpu/determinism_probe.py

Every iteration runs the same op on identical inputs, so any bitwise
difference between iterations is nondeterminism in the runtime (allocator
reuse, collective scheduling, kernel dispatch), not numerics.
"""
import os

import torch
import torch.nn.functional as F
import torch_tpu
import torch.distributed as dist

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
torch_tpu.tpu.set_device(rank)
dev = torch.device(f"tpu:{rank}")
dist.init_process_group(
    backend="sccl",
    rank=rank,
    world_size=world,
    pg_options=torch_tpu.ProcessGroupSCCLOptions(),
)

ITERS = 5


def report(name, outs):
    same = all(torch.equal(outs[0], o) for o in outs[1:])
    spread = max(float((o.float() - outs[0].float()).abs().max()) for o in outs)
    if rank == 0:
        print(f"{name}: bitwise_same={same} max_abs_delta={spread:.3e}", flush=True)


def repeatable(name, base, apply):
    outs = [apply(base).cpu() for _ in range(ITERS)]
    report(name, outs)


def churn(i):
    # Vary the size so later allocations are reused from different regions.
    junk = [
        torch.ones(1, 1024 * (17 + (i * 7) % 23), dtype=torch.bfloat16, device=dev)
        for _ in range(3)
    ]
    torch.tpu.synchronize()
    del junk


def repeatable_churn(name, base, apply):
    outs = []
    for i in range(ITERS):
        churn(i)
        outs.append(apply(base).cpu())
    report(name, outs)


torch.manual_seed(1234 + rank)
ar_bf16 = (torch.randn(1, 4096) * 4).bfloat16().to(dev)
ar_f32 = (torch.randn(1, 4096) * 4).float().to(dev)
mm_a = (torch.randn(32, 512) * 4).bfloat16().to(dev)
mm_w = (torch.randn(2048, 512) * 4).bfloat16().to(dev)
bmm_a = (torch.randn(1, 4, 8, 128) * 4).bfloat16().to(dev)
bmm_b = (torch.randn(1, 4, 128, 16) * 4).bfloat16().to(dev)
# Layer-0 attention projection with the real DSV4 shapes. q_a_proj is
# replicated, so the model readbacks showing it vary per rank and per trial
# mean the op itself is nondeterministic under allocator churn.
hs = (torch.randn(1, 6, 4096) * 0.1).bfloat16().to(dev)
wqa = (torch.randn(1024, 4096) * 0.05).bfloat16().to(dev)


def reduce_bf16(x):
    y = x.clone()
    dist.all_reduce(y)
    torch.tpu.synchronize()
    return y


def qa_linear(x):
    return F.linear(x, wqa)


def qa_norm(x):
    return F.rms_norm(F.linear(x, wqa), (1024,), None, 1e-6)


repeatable("all_reduce_bf16", ar_bf16, reduce_bf16)
repeatable("all_reduce_fp32", ar_f32, reduce_bf16)
repeatable("linear_bf16", mm_a, lambda x: F.linear(x, mm_w))
repeatable("matmul_2d_bf16", mm_a, lambda x: x.matmul(mm_w.t()))
repeatable("matmul_4d_bf16", bmm_a, lambda x: x.matmul(bmm_b))
repeatable("q_a_linear", hs, qa_linear)
repeatable_churn("q_a_linear_churn", hs, qa_linear)
repeatable_churn("q_a_linear_norm_churn", hs, qa_norm)

import time


def timeit(name, fn, iters=20):
    torch.tpu.synchronize()
    tic = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.tpu.synchronize()
    ms = (time.perf_counter() - tic) / iters * 1e3
    if rank == 0:
        print(f"{name}: {ms:.2f} ms", flush=True)


# Decode-shaped matmuls (M=1): what the per-token step is made of.
q_decode = (torch.randn(1, 4096) * 0.1).bfloat16().to(dev)
q_decode3 = (torch.randn(1, 1, 4096) * 0.1).bfloat16().to(dev)
q_b = (torch.randn(64 * 512 // 8, 1024) * 0.05).bfloat16().to(dev)
qa_1024 = (torch.randn(1024, 4096) * 0.05).bfloat16().to(dev)
moe_w = (torch.randn(2048, 4096) * 0.05).bfloat16().to(dev)
tok = (torch.randn(1, 1, 4096) * 0.1).bfloat16().to(dev)


def set_ppl(on):
    if on:
        os.environ["USE_PPL"] = "1"
    else:
        os.environ["USE_PPL"] = "0"


for mode in (1, 0):
    set_ppl(mode)
    tag = "ppl" if mode else "native"
    timeit(f"q_a_decode_{tag}", lambda: F.linear(q_decode3, qa_1024))
    timeit(f"q_b_decode_{tag}", lambda: F.linear(q_decode3, q_b))
    timeit(f"moe_gemm_decode_{tag}", lambda: F.linear(tok, moe_w))


for mode in (1, 0):
    set_ppl(mode)
    try:
        z = F.linear(q_decode3, qa_1024)
        torch.tpu.synchronize()
        if rank == 0:
            print(f"linear_3d_m1_{'ppl' if mode else 'native'}: ok {tuple(z.shape)}", flush=True)
    except Exception as e:
        if rank == 0:
            print(f"linear_3d_m1_{'ppl' if mode else 'native'}: {type(e).__name__}: {e}", flush=True)


def mix(a, b):
    # Numeric agreement between the two kernel paths on identical inputs.
    set_ppl(1)
    x = F.linear(q_decode3, qa_1024)
    set_ppl(0)
    y = F.linear(q_decode3, qa_1024)
    torch.tpu.synchronize()
    d = float((x.float() - y.float()).abs().max())
    if rank == 0:
        print(f"ppl_vs_native_max_abs_delta: {d:.3e} (max|y|={float(y.float().abs().max()):.3e})", flush=True)


mix(None, None)

print(f"rank {rank} done", flush=True)
dist.destroy_process_group()
