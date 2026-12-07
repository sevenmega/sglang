"""Raw backend correctness for the ops the DSV4 patches work around.

Imports neither `dsv4_tpu.patches` nor any model code: whatever it reports is
the torch_tpu backend itself. USE_PPL is read at process start, so run it once
per kernel mode:

    USE_PPL=0 python dsv4_raw_ops.py                # every group
    USE_PPL=0 python dsv4_raw_ops.py binary matmul  # selected groups

Groups: binary, softmax, matmul, fp32, stack, pow. `pow` runs last by default
because on USE_PPL=0 the tpudnn scalar-pow kernel HANGS on a negative base
(waiting on it wedges the board until a hardware reset), so it is worth running
on its own once the rest of the table is captured.
"""
import os
import sys

import torch
import torch_tpu  # noqa

DEV = "tpu:0"
torch.tpu.set_device(0)
G = torch.Generator().manual_seed(0)
R = lambda *s: torch.randn(*s, generator=G)


def maxabs(a, b):
    return (a.float().cpu() - b.float().cpu()).abs().max().item()


def case(name, cf, tf):
    try:
        a = cf()
        b = tf()
        torch.tpu.synchronize()
        d = maxabs(a, b)
        bad = d > 1e-2 or d != d
        flag = "PATCH NEEDED" if bad else "ok"
        print(f"{name:24s} maxabs={d:<12.4g} {flag}", flush=True)
    except Exception as e:
        print(f"{name:24s} EXC {type(e).__name__}: {str(e)[:80]}", flush=True)


def binary():
    f, b = R(4, 8), R(4, 8)
    case("fp32*bf16 mul",
         lambda: f * b.to(torch.bfloat16),
         lambda: f.to(DEV) * b.to(DEV).to(torch.bfloat16))
    case("fp32/bf16 div",
         lambda: f / b.to(torch.bfloat16),
         lambda: f.to(DEV) / b.to(DEV).to(torch.bfloat16))
    case("fp16*bf16 mul",
         lambda: f.to(torch.float16) * b.to(torch.bfloat16),
         lambda: f.to(DEV).to(torch.float16) * b.to(DEV))


def softmax():
    s = R(1, 2, 4, 8)
    for dim in (2, 1, -1):
        case(f"softmax 4d dim={dim}",
             lambda d=dim: torch.softmax(s, d),
             lambda d=dim: torch.softmax(s.to(DEV), d))


def matmul():
    a3, b3 = R(2, 3, 6, 64).bfloat16(), R(2, 3, 64, 8).bfloat16()
    case("matmul 4d",
         lambda: a3 @ b3,
         lambda: a3.to(DEV) @ b3.to(DEV))
    ba, bb = R(8, 6, 4).bfloat16(), R(8, 4, 5).bfloat16()
    case("bmm",
         lambda: torch.bmm(ba, bb),
         lambda: torch.bmm(ba.to(DEV), bb.to(DEV)))
    c2, d2 = R(6, 64).bfloat16(), R(64, 8).bfloat16()
    case("matmul 2d bf16",
         lambda: c2 @ d2,
         lambda: c2.to(DEV) @ d2.to(DEV))


def fp32():
    a2, b2 = R(64, 64), R(64, 64)
    case("matmul fp32 64x64",
         lambda: a2 @ b2,
         lambda: a2.to(DEV) @ b2.to(DEV))
    case("linear fp32",
         lambda: torch.nn.functional.linear(a2, b2.t()),
         lambda: torch.nn.functional.linear(a2.to(DEV), b2.t().to(DEV)))


def stack():
    for n in (8, 32, 64):
        parts = [R(32, 32) for _ in range(n)]
        case(f"stack {n}",
             lambda p=parts: torch.stack(p),
             lambda p=parts: torch.stack([t.to(DEV) for t in p]))


def pow_group():
    # Kept separate: negative bases hang the tpudnn path on USE_PPL=0.
    x = torch.tensor([-3.0, -1.5, 2.0, -0.5])
    case("pow(2) negative",
         lambda: x.pow(2),
         lambda: x.to(DEV).pow(2))
    case("square negative",
         lambda: x.square(),
         lambda: x.to(DEV).square())
    case("pow(3) negative",
         lambda: x.pow(3),
         lambda: x.to(DEV).pow(3))
    case("pow(tensor) negative",
         lambda: torch.pow(x, torch.full((4,), 2.0)),
         lambda: torch.pow(x.to(DEV), torch.full((4,), 2.0, device=DEV)))


def topk():
    sc = R(6, 256)
    case("topk values",
         lambda: torch.topk(sc, 6, dim=-1, sorted=False).values,
         lambda: torch.topk(sc.to(DEV), 6, dim=-1, sorted=False).values)
    case("topk indices",
         lambda: torch.topk(sc, 6, dim=-1, sorted=False).indices.sort(-1).values,
         lambda: torch.topk(sc.to(DEV), 6, dim=-1, sorted=False).indices.sort(-1).values)
    case("sort indices",
         lambda: torch.sort(sc, dim=-1).indices,
         lambda: torch.sort(sc.to(DEV), dim=-1).indices)


GROUPS = {"binary": binary, "softmax": softmax, "matmul": matmul,
          "fp32": fp32, "stack": stack, "pow": pow_group, "topk": topk}

print(f"USE_PPL={os.environ.get('USE_PPL', '<default>')}", flush=True)
wanted = sys.argv[1:] or ["binary", "softmax", "matmul", "fp32", "stack", "pow"]
for name in wanted:
    print(f"# {name}", flush=True)
    GROUPS[name]()
sys.stdout.flush()
