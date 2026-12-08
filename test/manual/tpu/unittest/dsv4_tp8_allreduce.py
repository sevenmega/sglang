"""Does SCCL `all_reduce(SUM)` work for the dtypes the TP path uses?

    torchrun --nproc_per_node 8 --nnodes 1 dsv4_tp8_allreduce.py

The TP forwards sum a bf16 `[tokens, hidden]` partial per sub-layer. Check
bf16 and fp32 on a tensor shaped like the real one, plus the empty-ish decode
case, and that repeated calls stay exact.
"""
import os

import torch
import torch.distributed as dist
import torch_tpu  # noqa

rank = int(os.environ["RANK"])
world = int(os.environ["WORLD_SIZE"])
torch.tpu.set_device(rank)
dist.init_process_group(
    backend="sccl", rank=rank, world_size=world,
    pg_options=torch_tpu.ProcessGroupSCCLOptions(),
)

for dtype in (torch.bfloat16, torch.float32):
    for tokens in (8, 1):
        x = torch.full((tokens, 4096), 1.0 + rank, dtype=dtype)
        x = x.to(f"tpu:{rank}")
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        torch.tpu.synchronize()
        got = x.float().cpu()
        want = float(sum(i + 1 for i in range(world)))
        print(f"{str(dtype):15s} tokens={tokens} min={got.min():.1f} max={got.max():.1f} "
              f"want={want:.1f} ok={bool((got == want).all())}", flush=True)

x = torch.zeros((1, 4096), dtype=torch.bfloat16).to(f"tpu:{rank}")
for i in range(20):
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
torch.tpu.synchronize()
print("20x zero-sum stays zero:", bool((x.float().cpu() == 0).all()), flush=True)
dist.barrier()
print(f"[rank {rank}] done", flush=True)
