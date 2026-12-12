"""All-gather a vocab-wide shard and reassemble it along the wide dim.

    python3 -m torch.distributed.run --nproc_per_node 2 --nnodes 1 \
        test/manual/tpu/basic/all_gather_wide.py

The SG2260E GDMA strided copy asserts ``src_W <= GDMA_MAX_W`` (65535) and
cannot split a row whose element count has no usable factorization, so
reassembling a rank-major gather with ``movedim`` aborts when one row is a wide
vocab shard: 75968 is Qwen3-0.6B's vocab over TP=2. A single row degenerates to
a flat copy, which is why only multi-request prefill failed. The chunked copy
below is the shape of the fix in
``sglang/srt/distributed/parallel_state.py:_concat_last_dim_in_chunks``; it is
duplicated here so the check runs without importing sglang, whose platform
plugin binds a device on import.

Every rank must print the same per-shard means, shard r holding rank r's fill
value, and a total of rows * width * sum(range(world)).
"""

import os

import torch
import torch.distributed as dist
import torch_tpu

WIDTH = 75968
_CHUNK = 32768


def concat_last_dim_in_chunks(gathered, input_size, world_size):
    width = input_size[-1]
    out = torch.empty(
        input_size[:-1] + (world_size * width,),
        dtype=gathered.dtype,
        device=gathered.device,
    )
    gathered = gathered.reshape((world_size,) + input_size)
    if gathered.numel() == 0:
        return out
    for rank in range(world_size):
        for col in range(0, width, _CHUNK):
            n = min(_CHUNK, width - col)
            out[..., rank * width + col : rank * width + col + n].copy_(
                gathered[rank][..., col : col + n]
            )
    return out


def main():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    torch_tpu.tpu.set_device(rank)
    device = torch.device(f"tpu:{rank}")
    dist.init_process_group(
        backend="sccl",
        rank=rank,
        world_size=world,
        pg_options=torch_tpu.ProcessGroupSCCLOptions(),
    )

    for rows in (1, 4, 32):
        shard = torch.full((rows, WIDTH), rank, dtype=torch.bfloat16, device=device)
        gathered = torch.empty(
            (world * rows, WIDTH), dtype=torch.bfloat16, device=device
        )
        dist.all_gather_into_tensor(gathered, shard)
        out = concat_last_dim_in_chunks(gathered, (rows, WIDTH), world)
        torch.tpu.synchronize()

        shard_means = [
            float(out[:, r * WIDTH : (r + 1) * WIDTH].float().mean())
            for r in range(world)
        ]
        print(
            f"rank {rank}: rows={rows} sum={float(out.float().sum())} "
            f"expected={rows * WIDTH * sum(range(world))} means={shard_means}",
            flush=True,
        )
        assert shard_means == [float(r) for r in range(world)], shard_means

    print(f"rank {rank}: OK", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
