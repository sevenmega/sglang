"""SCCL collectives on a 2-rank subgroup, the way SGLang's GroupCoordinator uses them.

    torchrun --nproc_per_node 2 --nnodes 1 tpu_sccl_group.py

`torch.distributed.new_group` with backend="sccl" needs an explicit
ProcessGroupSCCLOptions (a None argument is rejected by the creator). Each
iteration uses rank-dependent values, so a lost or double-counted collective
shows up as a wrong sum rather than a plausible-looking one.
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

group = dist.new_group(
    list(range(world)), backend="sccl",
    pg_options=torch_tpu.ProcessGroupSCCLOptions(),
)


def check(name, got, want, atol=1e-3):
    got = got.float().cpu()
    err = (got - want.float()).abs().max().item()
    print(f"{name:28s} maxerr={err:.4e} {'OK' if err <= atol else 'FAIL'} "
          f"got[0]={got.flatten()[0].item():.4f} want[0]={want.flatten()[0].item():.4f}",
          flush=True)


# 1) all_reduce on the subgroup, 20 rounds with fresh rank-dependent input.
for it in range(20):
    x = torch.full((1, 4096), 1.0 + rank, dtype=torch.bfloat16, device=DEV)
    dist.all_reduce(x, op=dist.ReduceOp.SUM, group=group)
    torch.tpu.synchronize()
    if it in (0, 19):
        want = torch.tensor([[sum(1.0 + r for r in range(world)) * 4096]])
        check(f"all_reduce_sub it={it}", x.float().sum().reshape(1, 1), want)

# 2) default-group all_reduce, same input, to compare paths.
x = torch.full((1, 4096), 1.0 + rank, dtype=torch.bfloat16, device=DEV)
dist.all_reduce(x, op=dist.ReduceOp.SUM)
torch.tpu.synchronize()
check("all_reduce_world", x.float().sum().reshape(1, 1),
      torch.tensor([[sum(1.0 + r for r in range(world)) * 4096]]))

# 3) all_gather_into_tensor on the subgroup.
inp = torch.full((1, 16), float(10 + rank), dtype=torch.bfloat16, device=DEV)
out = torch.empty((world, 16), dtype=torch.bfloat16, device=DEV)
dist.all_gather_into_tensor(out, inp, group=group)
torch.tpu.synchronize()
h = out.float().cpu()
want = torch.stack([torch.full((16,), float(10 + r)) for r in range(world)])
check("all_gather_into_tensor", h, want)
print(f"[rank {rank}] rows={h[:,0].tolist()}", flush=True)

print(f"[rank {rank}] done", flush=True)
