"""One all-reduce from ``multiprocessing.spawn`` children, SGLang-shaped.

    python tpu_spawn_reduce.py --world-size 8 [--imports sglang]

``test_all_reduce.py`` shows that N-rank SCCL works when torchrun launches the
processes; a ``sgl.Engine`` launched the same size hangs inside the first
collective. This isolates the launcher: the parent only imports torch_tpu (or
sglang, with ``--imports sglang``) and spawns the children, each of which binds
its chip and reduces four ones. The sum must come back as ``world_size`` on
every rank.

Prints a marker before and after the collective so a hang names the step, and
flushes every line: a blocked device op never gets to the next print.
"""
import argparse
import os
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _child(rank, world_size, port, imports):
    # The launcher env pins SGLANG_TPU_DEVICE_ID=0; keep that so the test sees
    # whatever the real scheduler sees.
    import torch_tpu

    if imports == "sglang":
        import sglang.srt.distributed.parallel_state  # noqa: F401
    torch_tpu.tpu.set_device(rank)
    dist.init_process_group(
        backend="sccl",
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=world_size,
        rank=rank,
        pg_options=torch_tpu.ProcessGroupSCCLOptions(),
    )
    print(f"[{rank}] world {world_size} init done", flush=True)
    t = torch.ones(4, dtype=torch.float32, device=f"tpu:{rank}")
    print(f"[{rank}] reduce begin", flush=True)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    print(f"[{rank}] reduce enqueued", flush=True)
    print(f"[{rank}] result {t.cpu().tolist()}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world-size", type=int, default=8)
    ap.add_argument("--port", type=int, default=29777)
    ap.add_argument("--imports", choices=("torch_tpu", "sglang"), default="torch_tpu")
    args = ap.parse_args()
    os.environ.setdefault("LOCAL_WORLD_SIZE", str(args.world_size))
    mp.set_start_method("spawn", force=True)
    mp.spawn(
        _child,
        args=(args.world_size, args.port, args.imports),
        nprocs=args.world_size,
        join=True,
    )


if __name__ == "__main__":
    sys.exit(main())
