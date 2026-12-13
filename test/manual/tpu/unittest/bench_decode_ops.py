"""Measure the floor a DSV4 decode step is built on.

Answers three questions the per-layer profile cannot:

  launch  -- what one trivial kernel costs wall-clock, with and without
             PPL_ASYNC_LAUNCH, so a layer's op count can be priced.
  gemm    -- what the MoE-shaped matmuls cost at decode batch sizes
             (M = 6 routed-expert rows, M = 48 for 8 tokens x 6 experts).
  stream  -- the copy bandwidth, which bounds a weight-streaming decode step,
             and what fp8 weights would save against bf16.

Every row is bracketed by a device synchronize and reported as a median of
several reps; the launch row is also reported back-to-back *unsynced* so one
kernel's drain is visible as the difference.

Run from a tpu_env.sh shell (needs the PPL/tpudnn library paths):
    python3 test/manual/tpu/unittest/bench_decode_ops.py [--device 0]
"""

import argparse
import statistics
import time

import torch
import torch_tpu  # noqa: F401  (registers the device)


def _time(fn, reps=5, warmup=2):
    for _ in range(warmup):
        fn()
    torch.tpu.synchronize()
    samples = []
    for _ in range(reps):
        tic = time.perf_counter()
        fn()
        torch.tpu.synchronize()
        samples.append(time.perf_counter() - tic)
    return statistics.median(samples) * 1e3


def _time_unsynced(fn, iters=200):
    fn()
    torch.tpu.synchronize()
    tic = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.tpu.synchronize()
    return (time.perf_counter() - tic) / iters * 1e3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    dev = f"tpu:{args.device}"

    tiny = torch.ones(1, dtype=torch.bfloat16, device=dev)
    stream = torch.ones(8, 4096, dtype=torch.bfloat16, device=dev)

    print("== launch floor", flush=True)
    print(f"1-elt add          synced   {_time(lambda: tiny + 1.0):8.3f} ms")
    print(f"1-elt add          unsynced {_time_unsynced(lambda: tiny + 1.0):8.3f} ms")
    print(f"[8,4096] add       synced   {_time(lambda: stream + 1.0):8.3f} ms")

    print("== gemm (bf16, M x K x N)", flush=True)
    gemms = [
        ("expert gate_up  M=6", 6, 4096, 4096),
        ("expert down     M=6", 6, 2048, 4096),
        ("6 experts batched M=48", 48, 4096, 4096),
        ("q_b             M=8", 8, 1024, 32768),
        ("o_a             M=8", 8, 32768, 1024),
        ("hc fn           M=8", 8, 4096, 96),
    ]
    for name, m, k, n in gemms:
        a = torch.randn(m, k, dtype=torch.bfloat16, device=dev)
        w = torch.randn(n, k, dtype=torch.bfloat16, device=dev).t().contiguous()
        ms = _time(lambda: a @ w)
        flops = 2 * m * k * n
        print(f"{name:24s} {m:4d}x{k:5d}x{n:5d}  {ms:8.3f} ms  "
              f"{flops / (ms * 1e-3) / 1e9:8.1f} GFLOP/s")
        del a, w
        torch.tpu.synchronize()

    print("== fp8", flush=True)
    try:
        w8 = torch.randn(4096, 4096, dtype=torch.bfloat16, device=dev).to(torch.float8_e4m3fn)
        a8 = torch.randn(8, 4096, dtype=torch.bfloat16, device=dev).to(torch.float8_e4m3fn)
    except Exception as exc:  # noqa: BLE001 - reporting, not handling
        print(f"device fp8 cast unsupported: {type(exc).__name__}: {exc}")
        w8 = a8 = None
    if w8 is not None:
        for label, fn in (
            ("fp8->bf16 cast 16.7M", lambda: w8.to(torch.bfloat16)),
            ("fp8 mm 8x4096x4096", lambda: a8 @ w8),
        ):
            try:
                print(f"{label:24s} {_time(fn, reps=3):8.3f} ms")
            except Exception as exc:  # noqa: BLE001 - reporting, not handling
                print(f"{label:24s} unsupported: {type(exc).__name__}: {exc}")
        del a8, w8
        torch.tpu.synchronize()

    print("== stream", flush=True)
    n = 128 << 20  # 128 MiB of bf16
    src = torch.ones(n // 2, dtype=torch.bfloat16, device=dev)
    dst = torch.empty_like(src)
    ms = _time(lambda: dst.copy_(src))
    print(f"dev->dev 128 MiB          {ms:8.3f} ms  {256 / ms / 1e-3 / 1e3:8.1f} GB/s")
    host = torch.ones(n // 2, dtype=torch.bfloat16)
    ms = _time(lambda: host.to(dev))
    print(f"host->dev 128 MiB         {ms:8.3f} ms")
    print("done", flush=True)


if __name__ == "__main__":
    main()
