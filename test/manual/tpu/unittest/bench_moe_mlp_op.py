"""Which shapes `fused_moe_mlp_w8a8_ep` will tile, and what it costs.

The op failed a tile search at the DSV4 decode shape (batch 1, hidden 4096,
intermediate 2048, 32 local experts, top-6, with the shared expert). This walks
batch and `has_shared` to find the boundary.

    USE_PPL=1 python3 unittest/bench_moe_mlp_op.py
"""

import sys
import time

import torch
import torch_tpu  # noqa: F401

DEV = "tpu:0"
H, I, E, K, BS = 4096, 2048, 32, 6, 128


def _fp8(shape, sx):
    return (torch.randn(*shape, generator=torch.Generator().manual_seed(sx)) * 0.05).to(
        torch.float8_e4m3fn
    ).to(DEV)


def _sc(shape, sx):
    return (torch.rand(*shape, generator=torch.Generator().manual_seed(sx)) * 0.01 + 0.01).to(DEV)


def _run(batch, has_shared):
    s = torch.Generator().manual_seed(7)
    x = (torch.randn(batch, H, generator=s) * 0.5).to(torch.bfloat16)
    # fp8 cast must happen on the host; the device has no fp8 copy path.
    xq = x.to(torch.float8_e4m3fn).to(DEV)
    xs = (torch.rand(batch, H // BS, generator=s) * 0.01 + 0.01).to(DEV)
    gw, uw, dw = _fp8((E, H, I), 1), _fp8((E, H, I), 2), _fp8((E, I, H), 3)
    gs, us, ds = _sc((E, H // BS, I // BS), 4), _sc((E, H // BS, I // BS), 5), _sc((E, I // BS, H // BS), 6)
    if has_shared:
        sh = (_fp8((H, I), 8), _fp8((H, I), 9), _fp8((I, H), 10),
              _sc((H // BS, I // BS), 11), _sc((H // BS, I // BS), 12), _sc((I // BS, H // BS), 13))
    else:
        sh = (None,) * 6
    idx = torch.rand(batch, 256, generator=s).argsort(dim=1)[:, :K].to(torch.int32).to(DEV)
    wts = torch.rand(batch, K, generator=s).to(torch.bfloat16).to(DEV)
    ids = torch.arange(E, dtype=torch.int32).to(DEV)
    sel = torch.empty(E, batch, dtype=torch.int32, device=DEV)
    wmid = torch.empty(K, batch, dtype=torch.int32, device=DEV)
    gbuf = torch.empty(E, batch, dtype=torch.int8, device=DEV)
    mbuf = torch.empty(E, batch, K, dtype=torch.int8, device=DEV)
    out = torch.zeros(batch, H, dtype=torch.bfloat16, device=DEV)

    def call():
        torch.ops.my_ops.fused_moe_mlp_w8a8_ep(
            out, xq, xs, gw, uw, dw, gs, us, ds, *sh, idx, wts, ids,
            sel, wmid, gbuf, mbuf, BS, E, K, 10.0, 1.0,
        )

    call()
    torch.tpu.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        call()
    torch.tpu.synchronize()
    return (time.perf_counter() - t0) / 5 * 1000


def main():
    for batch, shared in ((1, True), (2, True), (3, True), (64, True), (64, False),
                          (8, False), (2, False)):
        try:
            ms = _run(batch, shared)
            print(f"  batch={batch:2d} shared={int(shared)}  {ms:7.3f} ms")
        except Exception as exc:  # noqa: BLE001 - the tile search reports via raise
            print(f"  batch={batch:2d} shared={int(shared)}  FAILED: {str(exc)[:110]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
