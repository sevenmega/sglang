"""A matmul partial summed by SCCL `all_reduce`, with and without `retain.Guard`.

    torchrun --nproc_per_node 8 --nnodes 1 dsv4_tp8_allreduce2.py

Regression probe for the combination the TP forwards use: `F.linear` on each
rank, then one `all_reduce`, both inside and outside the `retain.Guard`
dispatch mode. The `-inf`/NaN this originally reported were board poisoning
from killed ranks, not this op sequence -- `dsv4_tp8_allreduce3.py` covers the
healthy-board behaviour by width and dtype.
"""
import os

import torch
import torch.distributed as dist
import torch_tpu  # noqa

from dsv4_tpu import retain

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
DEV = f"tpu:{rank}"
torch.tpu.set_device(rank)
dist.init_process_group(
    backend="sccl", rank=rank, world_size=world,
    pg_options=torch_tpu.ProcessGroupSCCLOptions(),
)

M, K, N = 8, 128, 128
g = torch.Generator().manual_seed(0)
Wh = (torch.randn(K, N, generator=g) * 0.05).bfloat16()
W = Wh.to(DEV)
torch.tpu.synchronize()


def check(name, x, fn):
    """x: [M,K] rank-dependent; expected = sum_r fn(x_r) computed on the host."""
    y = fn(x)
    dist.all_reduce(y, op=dist.ReduceOp.SUM)
    torch.tpu.synchronize()
    got = y.float().cpu()
    want = torch.stack([x.float() @ Wh.float() for x in xs]).sum(0)
    err = (got - want).abs().max().item()
    bad = int((got - want).abs().gt(0.05 * want.abs().max()).sum())
    print(f"{name:34s} maxerr={err:.3e} bad={bad} nan={int(torch.isnan(got).sum())}\n"
          f"    got[0,:4]={got[0,:4].tolist()}\n"
          f"    want[0,:4]={want[0,:4].tolist()}", flush=True)


xs = [(torch.full((M, K), 1.0 + r) * 0.1).bfloat16() for r in range(world)]
x_dev = xs[rank].to(DEV)
torch.tpu.synchronize()

z = x_dev.clone()
dist.all_reduce(z, op=dist.ReduceOp.SUM)
torch.tpu.synchronize()
zh = z.float().cpu()
print(f"sanity fill reduce: {zh[0,0].item():.4f} want={sum(0.1*(1+r) for r in range(world)):.4f} "
      f"all_same={bool((zh == zh[0,0]).all())}", flush=True)

check("mm bf16 outside Guard", x_dev, lambda x: x @ W)

with retain.Guard():
    check("mm bf16 inside Guard", x_dev, lambda x: x @ W)

x32 = xs[rank].float().to(DEV)
torch.tpu.synchronize()
W32 = Wh.float().to(DEV)
torch.tpu.synchronize()
want32 = torch.stack([x.float() @ Wh.float() for x in xs]).sum(0)
check("mm fp32 outside Guard", x32, lambda x: x @ W32)

with retain.Guard():
    y = x32 @ W32
    dist.all_reduce(y, op=dist.ReduceOp.SUM)
    torch.tpu.synchronize()
    got = y.float().cpu()
    want = want32
    print(f"{'mm fp32 inside Guard':34s} maxerr={(got-want).abs().max().item():.3e} "
          f"nan={int(torch.isnan(got).sum())}", flush=True)

dist.barrier()
print(f"[rank {rank}] done", flush=True)
