"""Cost of the per-layer TP sums at decode shape.

The TP=8 model does two all-reduces per layer, both on a
`[batch, 1, hidden]` bf16 activation (`_attn_tail` and `_moe_forward`), so a
step of batch 8 over 43 layers issues 86 of them. A single-process layer bench
never touches SCCL, so this measures that gap directly: the same shape, the
same count, with and without a sync per call (amortized vs latency), next to
an equal-size elementwise add as the launch-cost reference.

Launch:
    USE_PPL=1 LOCAL_WORLD_SIZE=8 torchrun --nproc_per_node 8 --nnodes 1 \
        unittest/bench_allreduce.py
"""
import os
import time

import torch
import torch.distributed as dist
import torch_tpu  # noqa

RANK = int(os.environ.get("RANK", 0))
WORLD = int(os.environ.get("WORLD_SIZE", 1))
DEV = f"tpu:{RANK}" if WORLD > 1 else "tpu:0"
PER_STEP = 86  # 2 per layer x 43 layers


def _sync():
    torch.tpu.synchronize()


def _time(fn, reps, sync_each):
    """Mean seconds per call, with an optional sync inside the timed region."""
    fn()  # warm up
    _sync()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
        if sync_each:
            _sync()
    _sync()
    return (time.perf_counter() - t0) / reps


def main():
    torch.tpu.set_device(RANK if WORLD > 1 else 0)
    if WORLD > 1:
        dist.init_process_group(backend="sccl", rank=RANK, world_size=WORLD,
                               pg_options=torch_tpu.ProcessGroupSCCLOptions())

    for batch in (1, 8):
        t = torch.randn(batch, 1, 4096, dtype=torch.bfloat16, device=DEV)
        ident = torch.ones_like(t)

        def reduce():
            dist.all_reduce(t, op=dist.ReduceOp.SUM)

        def add():
            t.add_(ident)

        def nothing():
            pass

        # Every rank must issue the same collectives; only the report is rank 0's.
        base = _time(nothing, 200, True)
        add_c = _time(add, 200, True)
        am = _time(reduce, 20, False)
        lat = _time(reduce, 20, True)
        if RANK == 0:
            print(f"batch {batch}: sync {base*1e6:.0f}us  add {add_c*1e6:.0f}us  "
                  f"all_reduce amortized {am*1e6:.0f}us  per-call(sync) "
                  f"{lat*1e6:.0f}us  -> step (86x amortized) "
                  f"{am*PER_STEP*1e3:.0f}ms, (86x latency) {lat*PER_STEP*1e3:.0f}ms",
                  flush=True)

    if WORLD > 1:
        dist.barrier()


if __name__ == "__main__":
    main()
