"""What does `mqa_single_attention` charge for: rows, window, or extras?

The decode profile puts 877 ms of a 1.35 s step inside this op, at 2.55 ms per
call for ~25 MFLOP of arithmetic -- about 2500x off the board's measured GEMM
rate. Pooling the eight rows into one call made it slower, so the cost is not
per-call overhead. This sweeps the three arguments that could carry it and
prints ms per call and ms per row, at the real DSV4 decode shape.

    USE_PPL=1 python3 unittest/bench_mqa_scale.py
"""

import sys
import time

import torch
import torch_tpu  # noqa: F401

DEV = "tpu:0"
H, D, ROPE = 64, 512, 64


def _case(rows, win, extra, iters=20):
    g = torch.Generator().manual_seed(7)
    q = (torch.randn(rows, H, D, generator=g) * 0.1).to(torch.bfloat16).to(DEV)
    kv = (torch.randn(rows, D, generator=g) * 0.1).to(torch.bfloat16).to(DEV)
    inv = torch.pow(torch.tensor(10000.0), -torch.arange(0, ROPE // 2, dtype=torch.float32) / ROPE)
    ang = 200.0 * inv
    cos, sin = (torch.cat([f(ang)] * 2, dim=-1).to(torch.bfloat16).to(DEV)
                for f in (torch.cos, torch.sin))
    cos = cos.expand(rows, -1).contiguous()
    sin = sin.expand(rows, -1).contiguous()

    # One ring per row, laid out back to back so slot ids are absolute.
    cache = torch.randn(rows * win, D, generator=g).to(torch.bfloat16).to(DEV)
    idx = torch.empty(rows, win, dtype=torch.int32, device=DEV)
    lens = torch.empty(rows, dtype=torch.int32, device=DEV)
    for r in range(rows):
        idx[r] = torch.arange(r * win, (r + 1) * win, dtype=torch.int32, device=DEV)
        lens[r] = win
    save = torch.arange(rows, dtype=torch.int32, device=DEV)
    total = torch.tensor([rows], dtype=torch.int32, device=DEV)
    sink = (torch.randn(H, generator=g) * 0.5).to(DEV)

    pool = ei = el = None
    if extra:
        pool = torch.randn(rows * extra, D, generator=g).to(torch.bfloat16).to(DEV)
        ei = torch.full((rows, extra), -1, dtype=torch.int32, device=DEV)
        el = torch.full((rows,), extra, dtype=torch.int32, device=DEV)
        for r in range(rows):
            ei[r] = torch.arange(r * extra, (r + 1) * extra, dtype=torch.int32, device=DEV)

    out = torch.empty(rows, H, D, dtype=torch.bfloat16, device=DEV)

    def call():
        torch.ops.my_ops.mqa_single_attention(
            out, q, kv, cos, sin, idx, lens, save, total, sink, cache,
            ei, el, pool, D ** -0.5,
        )

    for _ in range(3):
        call()
    torch.tpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        call()
    torch.tpu.synchronize()
    ms = (time.perf_counter() - t0) * 1e3 / iters
    return ms, ms / rows


def _sweep(title, cases, **fixed):
    print(f"\n{title}", flush=True)
    base = None
    for label, kw in cases:
        try:
            ms, per_row = _case(**{**fixed, **kw})
            if base is None:
                base = ms
            print(f"  {label:22s} {ms:7.2f} ms/call  {per_row:6.2f} ms/row"
                  f"  {ms / base:5.2f}x", flush=True)
        except Exception as exc:  # noqa: BLE001 - probe
            print(f"  {label:22s} FAILED: {str(exc)[:80]}", flush=True)


def main():
    _sweep("rows (win=128, extra=0)",
           [("rows=1", {"rows": 1}), ("rows=2", {"rows": 2}),
            ("rows=4", {"rows": 4}), ("rows=8", {"rows": 8})],
           win=128, extra=0)
    _sweep("window (rows=1, extra=0)",
           [(f"win={w}", {"win": w}) for w in (32, 64, 128, 256, 512)],
           rows=1, extra=0)
    _sweep("extras (rows=1, win=128)",
           [(f"extra={e}", {"extra": e}) for e in (0, 64, 128, 512)],
           rows=1, win=128)
    return 0


if __name__ == "__main__":
    sys.exit(main())
