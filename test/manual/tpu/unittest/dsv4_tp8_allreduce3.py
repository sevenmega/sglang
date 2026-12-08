"""SCCL all_reduce(SUM) across the widths the TP path sums.

    torchrun --nproc_per_node 8 --nnodes 1 dsv4_tp8_allreduce3.py

Each rank fills a [8, width] buffer with `0.1 * (1 + rank)`, so the reduced
value must be 3.6 everywhere. Rows are compared with a bf16-sized tolerance:
the ring kernel reduces each chunk in a different order, so the last bit can
differ per row even when the sum is right.
"""
import os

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
M = 8
want = sum(0.1 * (1 + r) for r in range(world))


def check(name, width, dtype, h):
    err = float((h - want).abs().max())
    tol = 1e-2 * want if dtype == torch.bfloat16 else 1e-4 * want
    print(f"{name} {str(dtype):15s} w={width:5d} got={h[0,0].item():.4f} "
          f"want={want:.4f} maxerr={err:.2e} ok={err <= tol}", flush=True)


for dtype in (torch.bfloat16, torch.float32):
    for width in (128, 256, 512, 1024, 2048, 4096):
        x = ((torch.full((M, width), 1.0 + rank) * 0.1).to(dtype)).to(DEV)
        torch.tpu.synchronize()
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        torch.tpu.synchronize()
        check("allreduce", width, dtype, x.float().cpu())

    x = torch.zeros((1, 4096), dtype=dtype, device=DEV)
    for _ in range(20):
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
    torch.tpu.synchronize()
    print(f"20x zero-sum {str(dtype):15s} stays zero: "
          f"{bool((x.float().cpu() == 0).all())}", flush=True)

dist.barrier()
print(f"[rank {rank}] done", flush=True)
