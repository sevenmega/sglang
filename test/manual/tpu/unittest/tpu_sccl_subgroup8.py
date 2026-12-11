"""Check SCCL collectives through ``new_group`` at 8 ranks.

    torchrun --nproc_per_node 8 --nnodes 1 unittest/tpu_sccl_subgroup8.py

SGLang builds its TP group with ``new_group(backend="sccl")`` rather than
letting torch_tpu patch the default ``init_process_group``, so the two paths
need to be compared on the same boards. Every step prints before and after a
``torch.tpu.synchronize()`` so a hang names the step that caused it.
"""
import os

import torch
import torch.distributed as dist
import torch_tpu

RANK = int(os.environ["RANK"])
WORLD = int(os.environ["WORLD_SIZE"])


def reduce_and_check(label, tensor, group):
    print(f"[{RANK}] {label} begin", flush=True)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
    torch.tpu.synchronize()
    print(f"[{RANK}] {label} done {tensor.cpu().tolist()}", flush=True)


def main():
    torch_tpu.tpu.set_device(RANK)
    device = f"tpu:{RANK}"
    dist.init_process_group(
        backend="sccl",
        rank=RANK,
        world_size=WORLD,
        pg_options=torch_tpu.ProcessGroupSCCLOptions(),
    )
    reduce_and_check("default", torch.ones(4, dtype=torch.float32, device=device), None)

    opts = torch_tpu.ProcessGroupSCCLOptions()
    full = dist.new_group(list(range(WORLD)), backend="sccl", pg_options=opts)
    reduce_and_check("full-subgroup", torch.ones(4, dtype=torch.float32, device=device), full)

    second = dist.new_group(
        list(range(WORLD)),
        backend="sccl",
        pg_options=torch_tpu.ProcessGroupSCCLOptions(),
    )
    reduce_and_check("second-subgroup", torch.ones(4, dtype=torch.float32, device=device), second)

    half = dist.new_group(
        list(range(WORLD // 2)),
        backend="sccl",
        pg_options=torch_tpu.ProcessGroupSCCLOptions(),
    )
    if RANK < WORLD // 2:
        reduce_and_check("half-subgroup", torch.ones(4, dtype=torch.float32, device=device), half)
    else:
        print(f"[{RANK}] half-subgroup skipped (not a member)", flush=True)
        torch.tpu.synchronize()
    print(f"[{RANK}] ALL DONE", flush=True)


if __name__ == "__main__":
    main()
