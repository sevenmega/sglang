"""Cost of one SCCL `all_reduce` plus the two syncs the TP path wraps it in.

    torchrun --nproc_per_node 8 --nnodes 1 dsv4_tp8_ar_latency.py

A TP decode step issues two of these per layer (attention and MoE) over 43
layers. The buffer is the shape the forwards actually sum, so this separates
the collective's cost from the surrounding `torch.tpu.synchronize()` calls.
"""
import os
import time

import torch
import torch.distributed as dist
import torch_tpu  # noqa

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
DEV = f"tpu:{rank}"
torch.tpu.set_device(rank)
dist.init_process_group(
    backend="sccl", rank=rank, world_size=world,
    pg_options=torch_tpu.ProcessGroupSCCLOptions(),
)


def bench(name, fn, n=50):
    for _ in range(5):
        fn()
    torch.tpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.tpu.synchronize()
    dt = (time.perf_counter() - t0) / n
    if rank == 0:
        print(f"{name:36s} {dt * 1000:8.1f} ms", flush=True)


def reduce_(x):
    dist.all_reduce(x, op=dist.ReduceOp.SUM)


for width in (4096, 32768):
    x = torch.zeros((1, width), dtype=torch.bfloat16, device=DEV)
    torch.tpu.synchronize()
    bench("sync only", torch.tpu.synchronize)
    bench("allreduce, no sync", lambda: reduce_(x))
    bench("sync + allreduce + sync",
          lambda: (torch.tpu.synchronize(), reduce_(x), torch.tpu.synchronize()))

print(f"[rank {rank}] done", flush=True)
